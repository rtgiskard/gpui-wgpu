#[path = "cg_water.rs"]
mod cg_water;
#[path = "scene_filters.rs"]
mod scene_filters;
use crate::gpu_material::{MaterialRenderer, PreparedMaterials};
use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuBackend, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use collections::FxHashMap;
use gpui::{
    AtlasTextureId, Background, Bounds, DevicePixels, GpuSpecs, Path, Point, PrimitiveBatch,
    ScaledPixels, Scene, Size, get_gamma_correction_ratios,
};
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use scene_filters::{SceneFilters, ScenePreparation};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;
const INITIAL_INSTANCE_DATA_CAPACITY: u64 = 2 * 1024 * 1024;
// Require sustained low demand instead of reallocating on transient small frames.
const INSTANCE_DATA_SHRINK_DELAY_FRAMES: u16 = 120;

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;
// Bound extra attachment storage even for very large or thin raster footprints.
const MSAA_SCRATCH_MAX_SLACK: u32 = 64;
const MSAA_SCRATCH_SHRINK_DELAY_FRAMES: u16 = 120;
const MSAA_SCRATCH_FAST_SHRINK_DELAY_FRAMES: u16 = 8;

struct MsaaScratchCapacity {
    extent: (u32, u32),
    low_frames: u16,
    low_peak: (u32, u32),
}

impl MsaaScratchCapacity {
    fn padded(demand: (u32, u32), limit: (u32, u32)) -> (u32, u32) {
        let axis = |used: u32, max: u32| {
            used.saturating_add(used.div_ceil(8).min(MSAA_SCRATCH_MAX_SLACK))
                .min(max)
        };
        (axis(demand.0, limit.0), axis(demand.1, limit.1))
    }

    fn new(demand: (u32, u32), limit: (u32, u32)) -> Self {
        Self {
            extent: Self::padded(demand, limit),
            low_frames: 0,
            low_peak: (0, 0),
        }
    }

    // Demand is nonzero and clipped to the physical viewport/device limit.
    fn update(&mut self, demand: (u32, u32), limit: (u32, u32)) -> bool {
        if demand.0 > self.extent.0
            || demand.1 > self.extent.1
            || self.extent.0 > limit.0
            || self.extent.1 > limit.1
        {
            *self = Self::new(demand, limit);
            return true;
        }
        let area = |extent: (u32, u32)| u64::from(extent.0) * u64::from(extent.1);
        let capacity_area = area(self.extent);
        if area(Self::padded(demand, limit)) <= capacity_area - capacity_area.div_ceil(4) {
            self.low_frames += 1;
            self.low_peak.0 = self.low_peak.0.max(demand.0);
            self.low_peak.1 = self.low_peak.1.max(demand.1);
            let excessive = |capacity: u32, used: u32| {
                capacity
                    > used
                        .saturating_mul(2)
                        .max(used.saturating_add(MSAA_SCRATCH_MAX_SLACK))
            };
            let delay = if excessive(self.extent.0, self.low_peak.0)
                || excessive(self.extent.1, self.low_peak.1)
            {
                MSAA_SCRATCH_FAST_SHRINK_DELAY_FRAMES
            } else {
                MSAA_SCRATCH_SHRINK_DELAY_FRAMES
            };
            if self.low_frames >= delay {
                let target = Self::padded(self.low_peak, limit);
                let previous = self.extent;
                // Axis peaks may come from different frames; reclamation must not grow.
                self.extent = (target.0.min(previous.0), target.1.min(previous.1));
                self.low_frames = 0;
                self.low_peak = (0, 0);
                return self.extent != previous;
            }
        } else {
            self.low_frames = 0;
            self.low_peak = (0, 0);
        }
        false
    }
}

/// Shader variant for backends with storage buffer support: the shared shader
/// logic plus the storage-buffer instance transport.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("image_sampling.wgsl"),
    include_str!("path_coverage.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for WebGL2, which has no storage buffers: the shared shader
/// logic plus the texture-based instance transport.
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("image_sampling.wgsl"),
    include_str!("path_coverage.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, which WebGL2 lacks, so
/// this variant only ever runs with the storage-buffer transport. The `enable`
/// directive must precede all declarations.
const SUBPIXEL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("image_sampling.wgsl"),
    include_str!("path_coverage.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

#[derive(Clone, Debug)]
#[repr(C)]
struct PathSprite {
    bounds: Bounds<ScaledPixels>,
    raster_origin: [f32; 2],
    pad: [f32; 2],
}

/// One shared scratch pair per resource generation, reused in command order.
/// Dropping handles never invalidates attachments retained by in-flight work.
struct MsaaScratch {
    _resolved: wgpu::Texture,
    resolved: wgpu::TextureView,
    _msaa: Option<wgpu::Texture>,
    msaa: Option<wgpu::TextureView>,
    texture: wgpu::BindGroup,
    capacity: MsaaScratchCapacity,
}

#[derive(Clone, Debug)]
#[repr(C)]
struct PathRasterizationVertex {
    xy_position: Point<ScaledPixels>,
    st_position: Point<f32>,
    color: Background,
    bounds: Bounds<ScaledPixels>,
    raster_origin: [f32; 2],
}

#[derive(Clone, Copy)]
struct NativeRasterBatch {
    start: usize,
    raster_bounds: Bounds<ScaledPixels>,
    vertices: usize,
    sprites: usize,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    quads: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    path_rasterization: wgpu::RenderPipeline,
    paths: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    isolated_subpixel_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
}

/// One frame allocation of instance data, ready to bind.
struct InstanceBinding {
    bind_group: wgpu::BindGroup,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the WebGL texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

struct InstanceBindings {
    quads: Option<InstanceBinding>,
    shadows: Option<InstanceBinding>,
    underlines: Option<InstanceBinding>,
    monochrome_sprites: Option<InstanceBinding>,
    subpixel_sprites: Option<InstanceBinding>,
    polychrome_sprites: Option<InstanceBinding>,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // WebGL2 has no storage buffers. A uint texture keeps the records available to both shader
    // stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        // Cloned into each draw binding, retaining this allocation after rollover.
        bind_group: wgpu::BindGroup,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: WgpuPipelines,
    tracker: Rc<crate::submission::SubmissionTracker>,
    materials: Rc<RefCell<MaterialRenderer>>,
    programs: Rc<RefCell<crate::gpu_program::ProgramRenderer>>,
    gpu_maintenance: gpui::GpuMaintenanceHandle,
    cg_water: Option<cg_water::CgWaterRenderer>,
    scene_filters: Option<SceneFilters>,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    globals_buffer: wgpu::Buffer,
    // Mirrors queue writes for this buffer generation, including failed frames
    // whose pending writes are flushed by record_frame's error path.
    last_globals: Option<GlobalParams>,
    last_gamma: Option<GammaParams>,
    globals_bind_group: wgpu::BindGroup,
    path_globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
    msaa_scratch: Option<MsaaScratch>,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

impl WgpuResources {
    fn invalidate_intermediate_textures(&mut self) {
        self.msaa_scratch = None;
    }

    fn invalidate_surface_targets(&mut self) {
        self.invalidate_intermediate_textures();
        if let Some(filters) = &mut self.scene_filters {
            filters.retire_targets();
        }
    }
}

struct WgpuRendererCore {
    resources: WgpuResources,
    atlas: Arc<WgpuAtlas>,
    path_globals_offset: u64,
    gamma_offset: u64,
    instance_data_capacity: u64,
    minimum_instance_data_capacity: u64,
    low_instance_data_frames: u16,
    low_instance_data_peak: u64,
    // CPU expansion scratch belongs to this core, not a scene or submitted GPU
    // work. Queue writes copy it before it is cleared and reused by the next batch.
    path_vertices: Vec<PathRasterizationVertex>,
    path_vertex_peak: usize,
    low_path_vertex_frames: u16,
    low_path_vertex_peak: usize,
    path_sprites: Vec<PathSprite>,
    path_sprite_peak: usize,
    low_path_sprite_frames: u16,
    low_path_sprite_peak: usize,
    material_ranges: Vec<Range<usize>>,
    low_material_range_frames: u16,
    low_material_range_peak: usize,
    native_rasters: Vec<NativeRasterBatch>,
    low_native_raster_frames: u16,
    low_native_raster_peak: usize,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    uses_webgl_instance_data: bool,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    adapter_info: wgpu::AdapterInfo,
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    backend: WgpuBackend,
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    msaa_allocations: u64,
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    msaa_raster_passes: u64,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: wgpu::Surface<'static>,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    state: RendererState,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Arc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    needs_redraw: bool,
}

impl WgpuRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = ctx_ref.is_none();
        let (context, surface) = match ctx_ref.as_mut() {
            Some(context) => {
                let window_handle = window
                    .window_handle()
                    .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;
                // Shared devices must keep using their originating instance. Only
                // preparing a new context may select a different backend.
                let surface = create_surface(&context.instance, window_handle.as_raw())?;
                context.check_compatible_with_surface(&surface)?;
                (context, surface)
            }
            None => {
                let (context, surface) = WgpuContext::for_window(window, &config, compositor_gpu)?;
                (ctx_ref.insert(context), surface)
            }
        };

        let atlas = Arc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Arc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, false, None, atlas)
    }

    /// Selects the renderer's configuration and supported transparent/opaque alpha modes.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let preferred_formats = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let surface_format = preferred_formats
            .iter()
            .find(|f| surface_caps.formats.contains(f))
            .copied()
            .or_else(|| {
                surface_caps
                    .formats
                    .iter()
                    .find(|format| !format.has_srgb_suffix())
                    .copied()
            })
            .or_else(|| surface_caps.formats.first().copied())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Arc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // A newly selected native context has already configured this exact surface.
        // Shared-context windows and browser surfaces still need their own configure.
        if !surface_configured {
            surface.configure(&context.device, &surface_config);
        }
        let surface_format = surface_config.format;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            state: RendererState::Ready { surface, core },
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            needs_redraw: false,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_webgl_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_webgl_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            texture,
        }
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instance_texture_bind_group"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                bind_group,
                width,
                height,
            },
            capacity,
        )
    }

    fn create_pipelines(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        path_sample_count: u32,
        dual_source_blending: bool,
        uses_webgl_instance_data: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/zed/issues",
                device.features(),
            );
        }
        let dual_source_blending =
            dual_source_blending && device_has_feature && !uses_webgl_instance_data;

        let shader_source = if uses_webgl_instance_data {
            WEBGL_SHADERS
        } else {
            STORAGE_BUFFER_SHADERS
        };
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpui_shaders"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let subpixel_shader_module = if dual_source_blending {
            Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_subpixel_shaders"),
                source: wgpu::ShaderSource::Wgsl(SUBPIXEL_SHADERS.into()),
            }))
        } else {
            None
        };

        let blend_mode = match alpha_mode {
            wgpu::CompositeAlphaMode::PreMultiplied => {
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
            }
            _ => wgpu::BlendState::ALPHA_BLENDING,
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let create_pipeline = |name: &str,
                               vs_entry: &str,
                               fs_entry: &str,
                               globals_layout: &wgpu::BindGroupLayout,
                               data_layout: &wgpu::BindGroupLayout,
                               texture_layout: Option<&wgpu::BindGroupLayout>,
                               topology: wgpu::PrimitiveTopology,
                               color_targets: &[Option<wgpu::ColorTargetState>],
                               sample_count: u32,
                               module: &wgpu::ShaderModule| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs_entry),
                    targets: color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let path_rasterization = create_pipeline(
            "path_rasterization",
            "vs_path_rasterization",
            "fs_path_rasterization",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleList,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            path_sample_count,
            &shader_module,
        );

        let paths = create_pipeline(
            "paths",
            "vs_path",
            "fs_path",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            1,
            &shader_module,
        );

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );
        let isolated_subpixel_sprites = create_pipeline(
            "isolated_subpixel_sprites",
            "vs_mono_sprite",
            "fs_isolated_subpixel_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let subpixel_sprites = if let Some(subpixel_module) = &subpixel_shader_module {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(create_pipeline(
                "subpixel_sprites",
                "vs_subpixel_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                1,
                subpixel_module,
            ))
        } else {
            None
        };

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target)],
            1,
            &shader_module,
        );

        WgpuPipelines {
            quads,
            shadows,
            path_rasterization,
            paths,
            underlines,
            mono_sprites,
            isolated_subpixel_sprites,
            subpixel_sprites,
            poly_sprites,
        }
    }

    fn create_path_intermediate(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("path_intermediate"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_msaa_if_needed(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> Option<(wgpu::Texture, wgpu::TextureView)> {
        if sample_count <= 1 {
            return None;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("path_msaa"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Some((texture, view))
    }
}

impl WgpuRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);

        let Some(core) = self.core_mut() else {
            return;
        };
        let backend = core.backend;
        let resources = &mut core.resources;

        // Browser WebGPU does not support synchronous polling. Native backends need
        // to finish in-flight work before submitted surface attachments are released.
        if !matches!(backend, WgpuBackend::BrowserWebGpu)
            && let Err(e) = resources.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
        {
            warn!("Failed to poll device during resize: {e:?}");
        }

        // Release ownership, never explicitly destroy a submitted attachment.
        // The next frame plans current demand after the surface is healthy.
        resources.invalidate_surface_targets();

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            core.is_bgr = is_bgr;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.surface_config.alpha_mode = new_alpha_mode;
        if let Some(core) = self.core_mut() {
            core.update_alpha_mode(new_alpha_mode);
        }

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Arc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        let presented = self.draw_inner(scene);
        if !presented {
            self.submit_pending_atlas_uploads();
        }
        presented
    }

    fn submit_pending_atlas_uploads(&self) {
        if !self.device_lost() {
            self.atlas.submit_pending_uploads();
        }
    }

    fn draw_inner(&mut self, scene: &Scene) -> bool {
        // Surface acquisition can fail or be deliberately skipped. Maintenance
        // still belongs to the real scene/window lifecycle in all those cases.
        if let Some(core) = self.core() {
            core.register_gpu_maintenance(scene);
        }
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return false;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return false;
        };

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                core.resources.invalidate_surface_targets();
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return false;
            }
        } else {
            self.failed_frame_count = 0;
        }

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return false;
            }
        };

        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let premultiplied_alpha =
            self.surface_config.alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        if let Err(error) = core.render_frame(
            scene,
            &frame_view,
            size,
            premultiplied_alpha,
            wgpu::Color::TRANSPARENT,
        ) {
            log::error!("{error:#}");
            return false;
        }

        core.resources.queue.present(frame);
        true
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Arc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new(&context.adapter, target_format);
        let uses_webgl_instance_data = context.uses_webgl_instance_data();
        let dual_source_blending =
            context.supports_dual_source_blending() && !uses_webgl_instance_data;
        let bind_group_layouts = Self::create_bind_group_layouts(&device, uses_webgl_instance_data);
        let pipelines = Self::create_pipelines(
            &device,
            &bind_group_layouts,
            target_format,
            alpha_mode,
            rendering_params.path_sample_count,
            dual_source_blending,
            uses_webgl_instance_data,
        );
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let path_globals_offset = globals_size.next_multiple_of(uniform_alignment);
        let gamma_offset = (path_globals_offset + globals_size).next_multiple_of(uniform_alignment);
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: gamma_offset + gamma_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_webgl_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_CAPACITY.min(max_instance_data_size);
            let (instance_data, capacity) = Self::create_instance_texture(
                &device,
                &bind_group_layouts.instances,
                initial_capacity,
                max_texture_dimension,
            );
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_CAPACITY.min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: 0,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let path_globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path_globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: path_globals_offset,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let max_texture_size = device.limits().max_texture_dimension_2d;
        let tracker = Rc::new(crate::submission::SubmissionTracker::default());
        let materials = Rc::new(RefCell::new(MaterialRenderer::new(
            tracker.clone(),
            target_format,
            alpha_mode,
            rendering_params.path_sample_count,
            context.adapter.get_downlevel_capabilities().flags,
        )));
        let programs = Rc::new(RefCell::new(crate::gpu_program::ProgramRenderer::default()));
        let gpu_maintenance: gpui::GpuMaintenanceHandle = {
            let materials = Rc::downgrade(&materials);
            let programs = Rc::downgrade(&programs);
            let tracker = Rc::downgrade(&tracker);
            let device = Arc::downgrade(&device);
            let errors = Arc::downgrade(context.errors());
            Rc::new(move |discard| {
                let (Some(materials), Some(programs), Some(device), Some(errors)) = (
                    materials.upgrade(),
                    programs.upgrade(),
                    device.upgrade(),
                    errors.upgrade(),
                ) else {
                    return gpui::GpuMaintenance::default();
                };
                if errors.device_lost() {
                    return gpui::GpuMaintenance::default();
                }
                let Some(tracker) = tracker.upgrade() else {
                    return gpui::GpuMaintenance::default();
                };
                let completed = tracker.poll(&device);
                materials.borrow_mut().maintain(completed, discard);
                programs.borrow_mut().maintain(completed, discard);
                if errors.device_lost() {
                    return gpui::GpuMaintenance::default();
                }
                gpui::GpuMaintenance {
                    pending: tracker.pending(),
                    redraw: tracker.take_redraw(discard),
                }
            })
        };

        Self {
            resources: WgpuResources {
                tracker,
                materials,
                programs,
                gpu_maintenance,
                scene_filters: None,
                cg_water: None,
                device,
                queue,
                pipelines,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                globals_buffer,
                last_globals: None,
                last_gamma: None,
                globals_bind_group,
                path_globals_bind_group,
                instance_data,
                msaa_scratch: None,
            },
            atlas,
            path_globals_offset,
            gamma_offset,
            instance_data_capacity,
            minimum_instance_data_capacity: instance_data_capacity,
            low_instance_data_frames: 0,
            low_instance_data_peak: 0,
            path_vertices: Vec::new(),
            path_vertex_peak: 0,
            low_path_vertex_frames: 0,
            low_path_vertex_peak: 0,
            path_sprites: Vec::new(),
            path_sprite_peak: 0,
            low_path_sprite_frames: 0,
            low_path_sprite_peak: 0,
            material_ranges: Vec::new(),
            low_material_range_frames: 0,
            low_material_range_peak: 0,
            native_rasters: Vec::new(),
            low_native_raster_frames: 0,
            low_native_raster_peak: 0,
            max_instance_data_size,
            instance_data_alignment,
            uses_webgl_instance_data,
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            msaa_allocations: 0,
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            msaa_raster_passes: 0,
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            adapter_info: context.adapter.get_info(),
            target_format,
            max_texture_size,
            backend: context.backend(),
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    #[cfg(test)]
    fn use_webgl_instance_data_for_test(&mut self) {
        self.uses_webgl_instance_data = true;
        self.dual_source_blending = false;
        self.instance_data_alignment = INSTANCE_TEXTURE_TEXEL_SIZE;
        self.max_instance_data_size = (u64::from(self.max_texture_size).pow(2)
            * INSTANCE_TEXTURE_TEXEL_SIZE)
            .min(MAX_INSTANCE_BUFFER_SIZE);
        // Keep globals/atlas layouts and their existing bindings. Only the instance
        // transport changes; pipelines must be rebuilt against that new layout.
        self.resources.bind_group_layouts.instances =
            Self::create_bind_group_layouts(&self.resources.device, true).instances;
        self.update_alpha_mode(wgpu::CompositeAlphaMode::Opaque);
        self.replace_instance_data(INITIAL_INSTANCE_DATA_CAPACITY.min(self.max_instance_data_size));
        self.minimum_instance_data_capacity = self.instance_data_capacity;
    }

    fn update_alpha_mode(&mut self, alpha_mode: wgpu::CompositeAlphaMode) {
        self.resources.pipelines = Self::create_pipelines(
            &self.resources.device,
            &self.resources.bind_group_layouts,
            self.target_format,
            alpha_mode,
            self.rendering_params.path_sample_count,
            self.dual_source_blending,
            self.uses_webgl_instance_data,
        );
    }

    fn ensure_msaa_scratch(&mut self, extent: (u32, u32), size: Size<DevicePixels>) {
        if extent.0 == 0 || extent.1 == 0 {
            self.resources.invalidate_intermediate_textures();
            return;
        }
        let device_limit = self.resources.device.limits().max_texture_dimension_2d;
        let limit = (
            (size.width.0 as u32).min(device_limit),
            (size.height.0 as u32).min(device_limit),
        );
        if let Some(pair) = self.resources.msaa_scratch.as_mut()
            && !pair.capacity.update(extent, limit)
        {
            return;
        }
        let capacity = self.resources.msaa_scratch.take().map_or_else(
            || MsaaScratchCapacity::new(extent, limit),
            |pair| pair.capacity,
        );
        // Submitted command buffers retain replaced handles until completion.
        let (width, height) = capacity.extent;
        let device = &self.resources.device;
        let (resolved_texture, resolved) =
            Self::create_path_intermediate(device, self.target_format, width, height);
        let (msaa_texture, msaa) = Self::create_msaa_if_needed(
            device,
            self.target_format,
            width,
            height,
            self.rendering_params.path_sample_count,
        )
        .map(|(texture, view)| (Some(texture), Some(view)))
        .unwrap_or((None, None));
        let texture = self.create_texture_bind_group("MSAA scratch resolve", &resolved);
        self.resources.msaa_scratch = Some(MsaaScratch {
            _resolved: resolved_texture,
            resolved,
            _msaa: msaa_texture,
            msaa,
            texture,
            capacity,
        });
        #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
        {
            self.msaa_allocations += 1;
        }
    }

    fn set_raster_viewport(
        pass: &mut wgpu::RenderPass<'_>,
        raster: Bounds<ScaledPixels>,
        size: Size<DevicePixels>,
    ) {
        // Original window-to-clip arithmetic and viewport scale preserve the
        // sample phase; only an integer translation changes attachment origin.
        pass.set_viewport(
            -raster.origin.x.0,
            -raster.origin.y.0,
            size.width.0 as f32,
            size.height.0 as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(
            0,
            0,
            raster.size.width.0 as u32,
            raster.size.height.0 as u32,
        );
    }

    fn draw_material_group(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        materials: &PreparedMaterials,
        group: &crate::gpu_material::MsaaGroup,
        size: Size<DevicePixels>,
    ) {
        #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
        {
            self.msaa_raster_passes += 1;
        }
        let pair = self.resources.msaa_scratch.as_ref().unwrap();
        let (target, resolve) = pair
            .msaa
            .as_ref()
            .map_or((&pair.resolved, None), |msaa| (msaa, Some(&pair.resolved)));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("material MSAA scratch rasterization"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: if pair.msaa.is_some() {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        let raster = group.raster_bounds;
        Self::set_raster_viewport(&mut pass, raster, size);
        for index in group.range.clone() {
            if group.range.len() > 1 {
                let bounds = materials.draws[&index].visible_bounds.intersect(&raster);
                if bounds.is_empty() {
                    continue;
                }
                pass.set_scissor_rect(
                    (bounds.origin.x.0 - raster.origin.x.0) as u32,
                    (bounds.origin.y.0 - raster.origin.y.0) as u32,
                    bounds.size.width.0 as u32,
                    bounds.size.height.0 as u32,
                );
            }
            self.resources
                .materials
                .borrow()
                .draw(materials, &materials.draws[&index], &mut pass);
        }
    }

    fn register_gpu_maintenance(&self, scene: &Scene) {
        scene.set_gpu_maintenance(self.resources.gpu_maintenance.clone());
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        premultiplied_alpha: bool,
        clear_color: wgpu::Color,
    ) -> Result<()> {
        self.register_gpu_maintenance(scene);
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        let globals = GlobalParams {
            viewport_size: [size.width.0 as f32, size.height.0 as f32],
            premultiplied_alpha: premultiplied_alpha as u32,
            pad: 0,
        };
        let path_globals = GlobalParams {
            premultiplied_alpha: 0,
            ..globals
        };
        if self.resources.last_globals != Some(globals) {
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                0,
                bytemuck::bytes_of(&globals),
            );
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                self.path_globals_offset,
                bytemuck::bytes_of(&path_globals),
            );
            self.resources.last_globals = Some(globals);
        }
        if self.resources.last_gamma != Some(gamma_params) {
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                self.gamma_offset,
                bytemuck::bytes_of(&gamma_params),
            );
            self.resources.last_gamma = Some(gamma_params);
        }

        self.record_frame(scene, target_view, size, clear_color)
    }

    fn record_frame(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
    ) -> Result<()> {
        let mut filters = self.resources.scene_filters.take();
        let result = self.record_frame_inner(scene, frame_view, size, clear_color, &mut filters);
        self.resources.scene_filters = filters;
        result.inspect_err(|_| {
            // Queue writes are staged before encoding; flush them even if the frame fails.
            self.low_instance_data_frames = 0;
            self.low_instance_data_peak = 0;
            self.low_path_vertex_frames = 0;
            self.low_path_vertex_peak = 0;
            self.low_path_sprite_frames = 0;
            self.low_path_sprite_peak = 0;
            self.resources.invalidate_surface_targets();
            self.release_frame_plan();
            self.atlas.before_submit();
            self.resources.queue.submit(std::iter::empty());
            self.resources.tracker.submit(&self.resources.queue);
        })
    }

    fn record_frame_inner(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        filters: &mut Option<SceneFilters>,
    ) -> Result<()> {
        let preparation =
            ScenePreparation::scan(scene, size, &self.resources.device, self.target_format)?;
        if preparation.has_filters {
            filters
                .get_or_insert_with(|| {
                    SceneFilters::new(&self.resources.device, self.target_format)
                })
                .prepare(&self.resources.device, &preparation, size);
        } else if let Some(filters) = filters.as_mut() {
            filters.retire_targets();
        }
        if preparation.has_water {
            let water = self.resources.cg_water.get_or_insert_with(|| {
                cg_water::CgWaterRenderer::new(&self.resources.device, self.target_format)
            });
            water.prepare(&self.resources.queue, scene, size)?;
        }
        let mut water_index = 0;
        let mut current_view = if preparation.has_filters {
            filters
                .as_ref()
                .expect("prepared scene filters")
                .view(0, frame_view)
        } else {
            frame_view.clone()
        };
        let mut filter_stack: SmallVec<[(gpui::SceneFilter, bool); 4]> = SmallVec::new();
        let mut filter_marker = 0;
        let frame_start_capacity = self.instance_data_capacity;
        let frame_start_path_capacity = self.path_vertices.capacity();
        self.path_vertex_peak = 0;
        let frame_start_sprite_capacity = self.path_sprites.capacity();
        let frame_start_material_range_capacity = self.material_ranges.capacity();
        let frame_start_native_raster_capacity = self.native_rasters.capacity();
        self.path_sprite_peak = 0;
        #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
        {
            self.msaa_raster_passes = 0;
        }
        let mut instance_offset = 0;
        let instance_bindings = self
            .write_instances(scene, &mut instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                )
            })?;
        self.prepare_texture_bind_groups(scene);
        self.resources
            .materials
            .borrow_mut()
            .configure_budget(scene.gpu_material_budget);
        self.material_ranges.clear();
        self.native_rasters.clear();
        let mut extent = (0u32, 0u32);
        if !scene.paths.is_empty() || !scene.gpu_draws.is_empty() {
            for batch in scene.batches() {
                match batch {
                    #[cfg(not(target_os = "macos"))]
                    PrimitiveBatch::Gpu(range) => self.material_ranges.push(range),
                    PrimitiveBatch::Paths(range) => {
                        // Native vertices form one packed intermediate; preserve
                        // the complete batch and its original composite sprites.
                        let bounds = scene.paths[range.clone()]
                            .iter()
                            .filter(|path| !path.vertices.is_empty())
                            .map(|path| path.clipped_bounds())
                            .reduce(|bounds, next| bounds.union(&next));
                        if let Some(raster) = bounds
                            .and_then(|bounds| crate::gpu_material::raster_bounds(bounds, size))
                        {
                            extent.0 = extent.0.max(raster.size.width.0 as u32);
                            extent.1 = extent.1.max(raster.size.height.0 as u32);
                            let paths = &scene.paths[range.clone()];
                            let vertices = paths.iter().try_fold(0usize, |count, path| {
                                count
                                    .checked_add(path.vertices.len())
                                    .context("native path vertex count overflow")
                            })?;
                            let sprites =
                                if paths.last().map(|path| path.order) == Some(paths[0].order) {
                                    paths.len()
                                } else {
                                    1
                                };
                            self.native_rasters.push(NativeRasterBatch {
                                start: range.start,
                                raster_bounds: raster,
                                vertices,
                                sprites,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        self.resources.tracker.begin_frame(&self.resources.device);
        let materials = self.resources.materials.borrow_mut().prepare(
            &self.resources.device,
            &scene.gpu_draws,
            size,
            Some(&self.material_ranges),
        );
        extent.0 = extent.0.max(materials.msaa_extent.0);
        extent.1 = extent.1.max(materials.msaa_extent.1);
        self.preflight_msaa_instance_data(scene, &materials, instance_offset)?;
        self.ensure_msaa_scratch(extent, size);

        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });
        let mut programs = self.resources.programs.borrow_mut();
        programs.prepare(
            crate::gpu_program::EncodeContext {
                device: &self.resources.device,
                queue: &self.resources.queue,
                encoder: &mut encoder,
            },
            self.target_format,
            &scene.gpu_draws,
            size,
            &self.resources.tracker,
        );
        drop(programs);

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &current_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            let mut native_raster_index = 0;
            for batch in scene.batches() {
                match batch {
                    PrimitiveBatch::CgWater(_) => {
                        if !preparation.has_water {
                            continue;
                        }
                        self.resources
                            .cg_water
                            .as_ref()
                            .expect("prepared water renderer")
                            .draw(&mut pass, water_index);
                        water_index += 1;
                    }
                    PrimitiveBatch::Filter(filter) => {
                        if !preparation.has_filters {
                            continue;
                        }
                        let filters = filters.as_mut().expect("prepared scene filters");
                        drop(pass);
                        let mut load = wgpu::LoadOp::Load;
                        let mut snapshot = false;
                        match filter {
                            gpui::SceneFilter::BeginEdgeFade { .. } => {
                                snapshot = filters.requires_snapshot(filter_marker);
                                filter_stack.push((filter, snapshot));
                                current_view = filters.view(filter_stack.len(), frame_view);
                                if !snapshot {
                                    load = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
                                }
                            }
                            gpui::SceneFilter::EndEdgeFade => {
                                let depth = filter_stack.len();
                                let (group, snapshot) =
                                    filter_stack.pop().expect("preflight balances groups");
                                filters.composite(
                                    &mut encoder,
                                    &self.resources.queue,
                                    depth,
                                    group,
                                    snapshot,
                                    frame_view,
                                );
                                current_view = filters.view(filter_stack.len(), frame_view);
                            }
                            gpui::SceneFilter::BackdropBlur {
                                bounds,
                                clip,
                                sigma,
                                opacity,
                            } => {
                                filters.blur(
                                    &mut encoder,
                                    &self.resources.queue,
                                    filter_stack.len(),
                                    bounds,
                                    clip,
                                    sigma,
                                    opacity,
                                );
                            }
                        }
                        pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("main pass after scene filter"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &current_view,
                                resolve_target: None,
                                depth_slice: None,
                                ops: wgpu::Operations {
                                    load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            ..Default::default()
                        });
                        if snapshot {
                            filters.snapshot(&self.resources.queue, filter_stack.len(), &mut pass);
                        }
                        filter_marker += 1;
                    }
                    #[cfg(not(target_os = "macos"))]
                    PrimitiveBatch::Gpu(range) => {
                        let mut indices = range.peekable();
                        while let Some(index) = indices.next() {
                            if matches!(scene.gpu_draws[index].source, gpui::GpuSource::Program(_))
                            {
                                self.resources.programs.borrow().draw(index, &mut pass);
                                continue;
                            }
                            let Some(draw) = materials.draws.get(&index) else {
                                continue;
                            };
                            if let Some(group) = materials.msaa_groups.get(&index) {
                                while indices.peek().is_some_and(|next| *next < group.range.end) {
                                    indices.next();
                                }
                                drop(pass);
                                self.draw_material_group(&mut encoder, &materials, group, size);
                                pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("main_pass_after_msaa"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &current_view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Load,
                                            store: wgpu::StoreOp::Store,
                                        },
                                        depth_slice: None,
                                    })],
                                    depth_stencil_attachment: None,
                                    ..Default::default()
                                });
                                self.draw_material_from_intermediate(
                                    group,
                                    &mut instance_offset,
                                    &mut pass,
                                )?;
                                continue;
                            }
                            if !draw.multisampled() {
                                self.resources
                                    .materials
                                    .borrow()
                                    .draw(&materials, draw, &mut pass);
                            }
                        }
                    }
                    PrimitiveBatch::Quads(range) => self.draw_instances(
                        &instance_bindings.quads,
                        &self.resources().pipelines.quads,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::Shadows(range) => self.draw_instances(
                        &instance_bindings.shadows,
                        &self.resources().pipelines.shadows,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::Paths(range) => {
                        let Some(plan) = self
                            .native_rasters
                            .get(native_raster_index)
                            .filter(|plan| plan.start == range.start)
                            .copied()
                        else {
                            continue;
                        };
                        native_raster_index += 1;
                        let raster = plan.raster_bounds;
                        let paths = &scene.paths[range];

                        drop(pass);
                        self.draw_paths_to_intermediate(
                            &mut encoder,
                            paths,
                            size,
                            raster,
                            &mut instance_offset,
                        )?;

                        pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("main_pass_continued"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &current_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                                depth_slice: None,
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });

                        self.draw_paths_from_intermediate(
                            paths,
                            raster,
                            &mut instance_offset,
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::Underlines(range) => self.draw_instances(
                        &instance_bindings.underlines,
                        &self.resources().pipelines.underlines,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.monochrome_sprites,
                            texture_id,
                            &self.resources().pipelines.mono_sprites,
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                        let resources = self.resources();
                        self.draw_sprites(
                            &instance_bindings.subpixel_sprites,
                            texture_id,
                            if !filter_stack.is_empty() {
                                &resources.pipelines.isolated_subpixel_sprites
                            } else {
                                resources
                                    .pipelines
                                    .subpixel_sprites
                                    .as_ref()
                                    .unwrap_or(&resources.pipelines.mono_sprites)
                            },
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.polychrome_sprites,
                            texture_id,
                            &self.resources().pipelines.poly_sprites,
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    // Surfaces are macOS-only for video playback and are not
                    // implemented by the WGPU renderer.
                    PrimitiveBatch::Surfaces(_surfaces) => {}
                }
            }
        }
        if let Some(filters) = filters.as_mut().filter(|_| preparation.has_filters) {
            filters.present(&mut encoder, &self.resources.queue, frame_view);
        }

        self.atlas.before_submit();
        let submission = self
            .resources()
            .queue
            .submit(std::iter::once(encoder.finish()));
        if submission.is_none() && !matches!(self.backend, WgpuBackend::BrowserWebGpu) {
            anyhow::bail!("frame submission did not start");
        }
        self.resources.programs.borrow_mut().submitted();
        self.resources.tracker.submit(&self.resources.queue);
        self.maintain_instance_data_capacity(instance_offset, frame_start_capacity);
        Self::maintain_path_scratch_capacity(
            &mut self.path_vertices,
            self.path_vertex_peak,
            frame_start_path_capacity,
            &mut self.low_path_vertex_frames,
            &mut self.low_path_vertex_peak,
        );
        Self::maintain_path_scratch_capacity(
            &mut self.path_sprites,
            self.path_sprite_peak,
            frame_start_sprite_capacity,
            &mut self.low_path_sprite_frames,
            &mut self.low_path_sprite_peak,
        );
        let material_ranges = self.material_ranges.len();
        Self::maintain_path_scratch_capacity(
            &mut self.material_ranges,
            material_ranges,
            frame_start_material_range_capacity,
            &mut self.low_material_range_frames,
            &mut self.low_material_range_peak,
        );
        let native_rasters = self.native_rasters.len();
        Self::maintain_path_scratch_capacity(
            &mut self.native_rasters,
            native_rasters,
            frame_start_native_raster_capacity,
            &mut self.low_native_raster_frames,
            &mut self.low_native_raster_peak,
        );
        Ok(())
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        Ok(InstanceBindings {
            quads: self.write_optional_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shadows: self.write_optional_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            underlines: self.write_optional_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_optional_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_optional_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_optional_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
        })
    }

    fn write_optional_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<Option<InstanceBinding>> {
        // An absent primitive kind has no scene batches, so it needs neither a
        // binding nor a padded allocation. MSAA preflight starts at this cursor.
        if instances.is_empty() {
            return Ok(None);
        }
        self.write_instance_binding(label, instance_offset, instances)
            .map(Some)
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn prepare_texture_bind_groups(&mut self, scene: &Scene) {
        if scene.monochrome_sprites.is_empty()
            && scene.subpixel_sprites.is_empty()
            && scene.polychrome_sprites.is_empty()
        {
            self.resources_mut().atlas_texture_bind_groups.clear();
            return;
        }
        let mut texture_ids = SmallVec::<[AtlasTextureId; 8]>::new();
        for batch in scene.batches() {
            let texture_id = match batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. } => texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }

        self.resources_mut()
            .atlas_texture_bind_groups
            .retain(|texture_id, _| texture_ids.contains(texture_id));

        for texture_id in texture_ids {
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }
    }

    fn draw_instances(
        &self,
        instances: &Option<InstanceBinding>,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let instances = instances
            .as_ref()
            .expect("nonempty instance batch was uploaded");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    fn draw_sprites(
        &self,
        sprite_instances: &Option<InstanceBinding>,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let sprite_instances = sprite_instances
            .as_ref()
            .expect("nonempty sprite batch was uploaded");
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &resources.globals_bind_group, &[]);
        pass.set_bind_group(1, &sprite_instances.bind_group, &[]);
        pass.set_bind_group(2, &texture.bind_group, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
        Ok(())
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    fn draw_material_from_intermediate(
        &mut self,
        group: &crate::gpu_material::MsaaGroup,
        instance_offset: &mut u64,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        self.path_sprites.clear();
        self.path_sprites.push(PathSprite {
            bounds: group.bounds,
            raster_origin: [
                group.raster_bounds.origin.x.0,
                group.raster_bounds.origin.y.0,
            ],
            pad: [0.0; 2],
        });
        self.composite_path_sprites(instance_offset, pass)
    }

    fn draw_paths_from_intermediate(
        &mut self,
        paths: &[Path<ScaledPixels>],
        raster: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        self.path_sprites.clear();
        let first_path = &paths[0];
        if paths.last().map(|p| &p.order) == Some(&first_path.order) {
            self.path_sprites.extend(paths.iter().map(|p| PathSprite {
                bounds: p.clipped_bounds(),
                raster_origin: [raster.origin.x.0, raster.origin.y.0],
                pad: [0.0; 2],
            }));
        } else {
            let mut bounds = first_path.clipped_bounds();
            for path in paths.iter().skip(1) {
                bounds = bounds.union(&path.clipped_bounds());
            }
            self.path_sprites.push(PathSprite {
                bounds,
                raster_origin: [raster.origin.x.0, raster.origin.y.0],
                pad: [0.0; 2],
            });
        }
        self.composite_path_sprites(instance_offset, pass)
    }

    fn composite_path_sprites(
        &mut self,
        instance_offset: &mut u64,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        let sprite_count = self.path_sprites.len() as u32;
        self.path_sprite_peak = self.path_sprite_peak.max(self.path_sprites.len());
        let mut sprites = std::mem::take(&mut self.path_sprites);
        let instances =
            self.write_instance_binding("path_sprites_bind_group", instance_offset, &sprites);
        sprites.clear();
        self.path_sprites = sprites;
        let instances = instances?;
        let resources = self.resources();
        pass.set_pipeline(&resources.pipelines.paths);
        pass.set_bind_group(0, &resources.globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &resources.msaa_scratch.as_ref().unwrap().texture, &[]);
        pass.draw(
            0..4,
            instances.first_instance..instances.first_instance + sprite_count,
        );
        Ok(())
    }

    fn draw_paths_to_intermediate(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        paths: &[Path<ScaledPixels>],
        size: Size<DevicePixels>,
        raster: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
    ) -> Result<()> {
        // The frame plan admits only batches with vertices and a visible raster
        // footprint, so an empty upload cannot reach this path.
        self.path_vertices.clear();
        for path in paths {
            let bounds = path.clipped_bounds();
            self.path_vertices
                .extend(path.vertices.iter().map(|v| PathRasterizationVertex {
                    xy_position: v.xy_position,
                    st_position: v.st_position,
                    color: path.color,
                    bounds,
                    raster_origin: [raster.origin.x.0, raster.origin.y.0],
                }));
        }

        self.path_vertex_peak = self.path_vertex_peak.max(self.path_vertices.len());
        // Temporarily move only the Vec header to allow the instance transport to
        // grow. Restore scratch even on upload failure; neither transport retains
        // a borrow after write_instance_binding returns.
        let mut vertices = std::mem::take(&mut self.path_vertices);
        let vertex_count = vertices.len() as u32;
        let vertex_binding = self.write_instance_binding(
            "path_rasterization_bind_group",
            instance_offset,
            &vertices,
        );
        vertices.clear();
        self.path_vertices = vertices;
        let vertex_binding = vertex_binding?;

        #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
        {
            self.msaa_raster_passes += 1;
        }
        let resources = self.resources();
        let pair = resources.msaa_scratch.as_ref().unwrap();
        let (target_view, resolve_target) = pair
            .msaa
            .as_ref()
            .map_or((&pair.resolved, None), |msaa| (msaa, Some(&pair.resolved)));

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("path_rasterization_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: if pair.msaa.is_some() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            Self::set_raster_viewport(&mut pass, raster, size);

            pass.set_bind_group(0, &resources.path_globals_bind_group, &[]);
            pass.set_bind_group(1, &vertex_binding.bind_group, &[]);
            pass.set_pipeline(&resources.pipelines.path_rasterization);
            pass.draw(
                vertex_binding.first_instance..vertex_binding.first_instance + vertex_count,
                0..1,
            );
        }

        Ok(())
    }

    fn release_frame_plan(&mut self) {
        self.material_ranges = Vec::new();
        self.low_material_range_frames = 0;
        self.low_material_range_peak = 0;
        self.native_rasters = Vec::new();
        self.low_native_raster_frames = 0;
        self.low_native_raster_peak = 0;
    }

    fn preflight_msaa_instance_data(
        &self,
        scene: &Scene,
        materials: &PreparedMaterials,
        mut offset: u64,
    ) -> Result<()> {
        if self.native_rasters.is_empty() && materials.msaa_groups.is_empty() {
            return Ok(());
        }
        let mut capacity = self.instance_data_capacity;
        let mut native_raster_index = 0;
        // Initial ordinary instance uploads already advanced offset. Replay the
        // remaining allocations in exact scene order, including composite data
        // and rollover/growth, before any attachment is allocated.
        for batch in scene.batches() {
            match batch {
                #[cfg(not(target_os = "macos"))]
                PrimitiveBatch::Gpu(range) => {
                    for index in range {
                        if materials.msaa_groups.contains_key(&index) {
                            self.instance_binding_allocation::<PathSprite>(
                                1,
                                &mut offset,
                                &mut capacity,
                            )?;
                        }
                    }
                }
                PrimitiveBatch::Paths(range) => {
                    if let Some(plan) = self
                        .native_rasters
                        .get(native_raster_index)
                        .filter(|plan| plan.start == range.start)
                    {
                        self.instance_binding_allocation::<PathRasterizationVertex>(
                            plan.vertices,
                            &mut offset,
                            &mut capacity,
                        )?;
                        self.instance_binding_allocation::<PathSprite>(
                            plan.sprites,
                            &mut offset,
                            &mut capacity,
                        )?;
                        native_raster_index += 1;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Pure allocation cursor shared by admission and the actual writer. This
    /// preserves transport limits, alignment, and maximum-capacity rollover.
    fn instance_binding_allocation<T>(
        &self,
        count: usize,
        cursor: &mut u64,
        capacity: &mut u64,
    ) -> Result<(u64, u64)> {
        let stride = std::mem::size_of::<T>() as u64;
        let size = u64::try_from(count)?
            .checked_mul(stride)
            .context("instance data byte count overflow")?
            .max(16);
        let (alignment, allocation_size) = if self.uses_webgl_instance_data {
            // Texture records start on both an instance and a texel boundary;
            // the final texel's padding may not overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride.max(1)),
                size.checked_next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE)
                    .context("instance texture allocation overflow")?,
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        };
        let mut offset = cursor
            .checked_next_multiple_of(alignment)
            .context("instance data offset overflow")?;
        let end = offset
            .checked_add(allocation_size)
            .context("instance data range overflow")?;
        if end > *capacity {
            let grown = capacity
                .saturating_mul(2)
                .max(
                    allocation_size
                        .checked_next_power_of_two()
                        .context("instance data capacity overflow")?,
                )
                .min(self.max_instance_data_size);
            anyhow::ensure!(
                grown >= allocation_size,
                "instance data needs {allocation_size} bytes, above the maximum of {}",
                self.max_instance_data_size
            );
            anyhow::ensure!(
                grown > *capacity,
                "frame instance data exceeds the {}-byte maximum",
                self.max_instance_data_size
            );
            *capacity = grown;
            offset = 0;
        }
        if self.uses_webgl_instance_data {
            u32::try_from(offset / stride.max(1)).context("instance index exceeds u32 range")?;
        }
        *cursor = offset + allocation_size;
        Ok((offset, size))
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let data = unsafe { Self::instance_bytes(instances) };
        let mut capacity = self.instance_data_capacity;
        let (offset, size) =
            self.instance_binding_allocation::<T>(instances.len(), instance_offset, &mut capacity)?;
        if capacity != self.instance_data_capacity {
            log::debug!(
                "instance data grown from {} to {capacity}",
                self.instance_data_capacity
            );
            self.replace_instance_data(capacity);
        }
        let stride = (std::mem::size_of::<T>() as u64).max(1);

        let first_instance = if self.uses_webgl_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage(buffer) => resources.queue.write_buffer(buffer, offset, data),
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        let bind_group = match &resources.instance_data {
            InstanceData::Storage(buffer) => {
                resources
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: &resources.bind_group_layouts.instances,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer,
                                offset,
                                size: NonZeroU64::new(size),
                            }),
                        }],
                    })
            }
            InstanceData::Texture { bind_group, .. } => bind_group.clone(),
        };
        Ok(InstanceBinding {
            bind_group,
            first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            // Finish a partial first row, then upload every complete row in one
            // rectangle. Leave a partial last row and its padded texel separate.
            // Clamp to the actual allocation so overflow follows the existing
            // diagnostic path on the next iteration rather than a GPU error.
            let full_rows = if x == 0 {
                (complete_texels / u64::from(*width)).min(u64::from(*height - y))
            } else {
                0
            };
            let (row_texels, rows) = if full_rows > 0 {
                (u64::from(*width), full_rows as u32)
            } else {
                (complete_texels.min(available_texels), 1)
            };
            let texels = row_texels * u64::from(rows);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((row_texels * INSTANCE_TEXTURE_TEXEL_SIZE) as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: row_texels as u32,
                        height: rows,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    // Match scene scratch's 4096/1024 high/low water and the instance transport's
    // 120-frame delay. Demand is captured during expansion, never by a scene scan.
    fn maintain_path_scratch_capacity<T>(
        scratch: &mut Vec<T>,
        peak: usize,
        frame_start_capacity: usize,
        low_frames: &mut u16,
        low_peak: &mut usize,
    ) {
        let capacity = scratch.capacity();
        if capacity != frame_start_capacity || capacity <= 4096 || peak > capacity / 4 {
            *low_frames = 0;
            *low_peak = 0;
            return;
        }
        *low_frames += 1;
        *low_peak = (*low_peak).max(peak);
        if *low_frames >= INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            scratch.shrink_to((*low_peak * 2).max(1024));
            *low_frames = 0;
            *low_peak = 0;
        }
    }

    fn maintain_instance_data_capacity(&mut self, used: u64, frame_start_capacity: u64) {
        if self.instance_data_capacity != frame_start_capacity
            || self.instance_data_capacity <= self.minimum_instance_data_capacity
            || used > self.instance_data_capacity / 4
        {
            self.low_instance_data_frames = 0;
            self.low_instance_data_peak = 0;
            return;
        }

        self.low_instance_data_frames += 1;
        self.low_instance_data_peak = self.low_instance_data_peak.max(used);
        if self.low_instance_data_frames < INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            return;
        }

        let capacity = (self.low_instance_data_peak * 2)
            .next_power_of_two()
            .max(self.minimum_instance_data_capacity)
            .min(self.max_instance_data_size);
        self.replace_instance_data(capacity);
        self.low_instance_data_frames = 0;
        self.low_instance_data_peak = 0;
    }

    fn replace_instance_data(&mut self, capacity: u64) {
        // Earlier bind groups and submitted commands retain the old allocation.
        // Only subsequent writes use the replacement; never destroy or wait here.
        let uses_webgl_instance_data = self.uses_webgl_instance_data;
        let resources = self.resources_mut();
        if uses_webgl_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) = Self::create_instance_texture(
                &resources.device,
                &resources.bind_group_layouts.instances,
                capacity,
                max_texture_dimension,
            );
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.submit_pending_atlas_uploads();
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { core, surface } => {
                drop(surface);
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
        // Drop intermediate textures since they reference the old surface size.
        if let Some(core) = self.core_mut() {
            core.resources.invalidate_surface_targets();
            core.path_vertices = Vec::new();
            core.path_vertex_peak = 0;
            core.low_path_vertex_frames = 0;
            core.low_path_vertex_peak = 0;
            core.path_sprites = Vec::new();
            core.path_sprite_peak = 0;
            core.low_path_sprite_frames = 0;
            core.low_path_sprite_peak = 0;
            core.release_frame_plan();
        }
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window). Keeps the device, queue, atlas, and
    /// material uploads alive. Ordinary pipelines rebuild only if alpha changes.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = create_surface(instance, window_handle.as_raw())?;

        let width = (config.size.width.0 as u32).clamp(1, self.max_texture_size);
        let height = (config.size.height.0 as u32).clamp(1, self.max_texture_size);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        let alpha_changed = alpha_mode != self.surface_config.alpha_mode;

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        if alpha_changed {
            core.update_alpha_mode(alpha_mode);
        }
        surface.configure(&core.resources.device, &self.surface_config);
        core.resources.invalidate_surface_targets();
        self.state = RendererState::Ready { surface, core };

        Ok(())
    }

    pub fn destroy(&mut self) {
        self.submit_pending_atlas_uploads();
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };
        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let (new_context, surface) =
                WgpuContext::for_window_rejecting_software(window, &config, self.compositor_gpu)?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let window_handle = window
                .window_handle()
                .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
struct HeadlessRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl HeadlessRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<HeadlessRenderTarget>,
    observed_error_generation: u64,
    transparent: bool,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl WgpuHeadlessRenderer {
    pub fn new() -> anyhow::Result<Self> {
        Self::new_comparison(false, false)
    }

    /// Headless output configuration for cross-binary baseline comparisons.
    pub fn new_for_msaa_comparison(transparent: bool) -> anyhow::Result<Self> {
        Self::new_comparison(transparent, false)
    }

    pub fn new_for_msaa_comparison_srgb(transparent: bool) -> anyhow::Result<Self> {
        Self::new_comparison(transparent, true)
    }

    pub fn path_sample_count(&self) -> u32 {
        self.core.rendering_params.path_sample_count
    }

    /// Current renderer-owned pair extent and cumulative pair allocations.
    pub fn msaa_attachment_stats(&self) -> (Option<(u32, u32)>, u64) {
        (
            self.core
                .resources
                .msaa_scratch
                .as_ref()
                .map(|pair| pair.capacity.extent),
            self.core.msaa_allocations,
        )
    }

    /// Renderer-retained attachment bytes and last frame's offscreen passes.
    /// Excludes the output target and retired handles retained by the GPU queue.
    pub fn msaa_frame_stats(&self) -> (u64, u64) {
        let bytes = self.core.resources.msaa_scratch.as_ref().map_or(0, |pair| {
            let samples = self.core.rendering_params.path_sample_count;
            let copies = if samples > 1 { 1 + samples } else { 1 };
            u64::from(pair.capacity.extent.0)
                * u64::from(pair.capacity.extent.1)
                * u64::from(copies)
                * u64::from(self.core.target_format.block_copy_size(None).unwrap())
        });
        (bytes, self.core.msaa_raster_passes)
    }

    pub fn render_scene_no_readback(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<()> {
        self.render(scene, size)
    }

    pub fn wait_for_gpu(&mut self) -> anyhow::Result<()> {
        self.core.resources.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        self.check_gpu_errors()
    }

    fn new_comparison(transparent: bool, srgb: bool) -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        let target_format = if srgb {
            target_format.add_srgb_suffix()
        } else {
            target_format
        };
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        let atlas = Arc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(
            &context,
            atlas,
            target_format,
            if transparent {
                wgpu::CompositeAlphaMode::PreMultiplied
            } else {
                wgpu::CompositeAlphaMode::Opaque
            },
        );

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
            transparent,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }

        let texture = self
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("headless_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.core.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_target = Some(HeadlessRenderTarget { texture, view });
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        self.ensure_render_target(size)?;
        let view = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?
            .view
            .clone();
        self.core.render_frame(
            scene,
            &view,
            size,
            self.transparent,
            if self.transparent {
                wgpu::Color::TRANSPARENT
            } else {
                wgpu::Color::BLACK
            },
        )?;
        Ok(())
    }

    /// Copies the current render target back to the CPU. Dimensions come from the
    /// target texture itself, so the copy can never disagree with what was rendered.
    fn read_image(&mut self) -> anyhow::Result<image::RgbaImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let width = target.texture.width();
        let height = target.texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Headless render target row size overflowed"))?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or_else(|| anyhow::anyhow!("Headless padded row size overflowed"))?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or_else(|| anyhow::anyhow!("Headless readback buffer size overflowed"))?;
        anyhow::ensure!(
            buffer_size <= self.core.resources.device.limits().max_buffer_size,
            "Headless readback buffer size {buffer_size} exceeds maximum buffer size {}",
            self.core.resources.device.limits().max_buffer_size
        );
        let readback_buffer = self
            .core
            .resources
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("headless_readback_buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.core
                .resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("headless_readback_encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .core
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()))
            .ok_or_else(|| anyhow::anyhow!("headless readback submission did not start"))?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    log::error!("Headless readback receiver was dropped before mapping completed");
                }
            });
        self.core
            .resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| anyhow::anyhow!("Failed to wait for headless rendering: {error}"))?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|error| anyhow::anyhow!("Failed to receive headless mapping result: {error}"))?
            .map_err(|error| anyhow::anyhow!("Failed to map headless readback buffer: {error}"))?;
        // Mapping succeeded. Drop any view and unmap on both success and error,
        // including errors reported while waiting or obtaining the mapped range.
        let pixels = (|| -> anyhow::Result<Vec<u8>> {
            self.check_gpu_errors()?;
            let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
            let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
                .map_err(|_| anyhow::anyhow!("Headless image size exceeds addressable memory"))?;
            let mut pixels = Vec::with_capacity(pixel_capacity);
            for row in mapped_data
                .chunks_exact(padded_bytes_per_row as usize)
                .take(height as usize)
            {
                pixels.extend_from_slice(&row[..bytes_per_row as usize]);
            }
            Ok(pixels)
        })();
        readback_buffer.unmap();
        let mut pixels = pixels?;

        if matches!(
            self.core.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }

        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("Failed to create image from headless pixel data"))
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.render(scene, size)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

struct RenderingParameters {
    path_sample_count: u32,
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new(adapter: &wgpu::Adapter, surface_format: wgpu::TextureFormat) -> Self {
        use std::env;

        let format_features = adapter.get_texture_format_features(surface_format);
        let path_sample_count = [4, 2, 1]
            .into_iter()
            .find(|&n| format_features.flags.sample_count_supported(n))
            .unwrap_or(1);

        let gamma = env::var("ZED_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("ZED_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("ZED_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            path_sample_count,
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite,
        PolychromeSprite, Quad, Shadow, Size, SubpixelSprite, Underline, linear_color_stop,
        linear_gradient,
    };
    #[cfg(target_os = "linux")]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    #[test]
    fn msaa_capacity_slack_respects_thin_and_device_sized_limits() {
        for demand in [(1, 8192), (8192, 1), (u32::MAX - 1, u32::MAX)] {
            let limit = (u32::MAX, u32::MAX);
            let capacity = MsaaScratchCapacity::new(demand, limit).extent;
            assert!(capacity.0 >= demand.0 && capacity.1 >= demand.1);
            assert!(capacity.0 - demand.0 <= MSAA_SCRATCH_MAX_SLACK);
            assert!(capacity.1 - demand.1 <= MSAA_SCRATCH_MAX_SLACK);
            assert_eq!(MsaaScratchCapacity::new(demand, demand).extent, demand);
        }
    }

    #[test]
    fn msaa_capacity_reuses_slack_and_reclaims_sustained_low_demand() {
        let limit = (2048, 2048);
        let mut capacity = MsaaScratchCapacity::new((800, 600), limit);
        let initial = capacity.extent;
        assert!(initial.0 > 800 && initial.0 <= 864);
        assert!(initial.1 > 600 && initial.1 <= 664);
        assert!(!capacity.update((801, 601), limit));
        for _ in 0..MSAA_SCRATCH_SHRINK_DELAY_FRAMES {
            assert!(!capacity.update((100, 100), limit));
            assert!(!capacity.update((800, 600), limit));
        }
        for _ in 1..MSAA_SCRATCH_FAST_SHRINK_DELAY_FRAMES {
            assert!(!capacity.update((100, 100), limit));
        }
        assert!(capacity.update((100, 100), limit));
        assert!(capacity.extent.0 >= 100 && capacity.extent.0 < initial.0);
        assert!(capacity.extent.1 >= 100 && capacity.extent.1 < initial.1);
        assert!(!capacity.update((100, 100), limit));
        assert!(capacity.update((800, 600), limit));
        assert!(capacity.update((400, 300), (400, 300)));
        assert!(capacity.extent.0 <= 400 && capacity.extent.1 <= 300);
    }

    #[test]
    fn msaa_capacity_moderate_shrink_tracks_whole_interval_peak() {
        let limit = (2048, 2048);
        let mut capacity = MsaaScratchCapacity::new((800, 800), limit);
        let initial = capacity.extent;
        for frame in 1..MSAA_SCRATCH_SHRINK_DELAY_FRAMES {
            let demand = if frame % 2 == 0 {
                (600, 500)
            } else {
                (500, 600)
            };
            assert!(!capacity.update(demand, limit));
        }
        assert!(capacity.update((500, 600), limit));
        assert!(capacity.extent.0 >= 600 && capacity.extent.0 < initial.0);
        assert!(capacity.extent.1 >= 600 && capacity.extent.1 < initial.1);
        assert!(!capacity.update((600, 500), limit));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn msaa_scratch_survives_alpha_pipeline_rebuild() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new_for_msaa_comparison(false)?;
        anyhow::ensure!(
            renderer.path_sample_count() == 4,
            "this regression requires a GPU adapter supporting 4x MSAA"
        );
        let frame = gpui::GpuFrame::waveform(
            vec![gpui::GpuWaveformColumn { levels: [0.5; 4] }],
            gpui::GpuPalette::new(&[[1.0, 0.0, 0.0, 1.0]; 2], 2)?,
            gpui::GpuWaveformParams { palette_start: 0.0 },
            gpui::GpuLimits {
                max_waveform_columns: 1,
                max_palette_colors: 2,
                ..Default::default()
            },
        )
        .map_err(anyhow::Error::msg)?;
        let bounds = solid_quad(4.0, 4.0, 24.0, 16.0, gpui::red()).bounds;
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::GpuDraw {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            scale_factor: 1.0,
            opacity: 1.0,
            source: gpui::GpuSource::Fixed(frame),
        });
        scene.finish();
        let size = gpui::size(DevicePixels(32), DevicePixels(24));
        let before = renderer.render_scene_to_image(&scene, size)?;
        let attachments = renderer.msaa_attachment_stats();
        assert!(attachments.0.is_some(), "MSAA scratch must be allocated");
        assert_eq!(before.get_pixel(8, 10).0, [255, 0, 0, 255]);
        for alpha in [
            wgpu::CompositeAlphaMode::PostMultiplied,
            wgpu::CompositeAlphaMode::Opaque,
        ] {
            // The real transparency transition rebuilds pipelines but keeps attachments.
            renderer.core.update_alpha_mode(alpha);
            let after = renderer.render_scene_to_image(&scene, size)?;
            assert_eq!(before, after);
            assert_eq!(renderer.msaa_attachment_stats(), attachments);
        }
        Ok(())
    }

    #[test]
    fn path_staging_reclaims_only_after_sustained_low_demand() {
        let mut scratch = Vec::<PathSprite>::with_capacity(8192);
        let capacity = scratch.capacity();
        let mut low_frames = 0;
        let mut low_peak = 0;
        for _ in 1..INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            WgpuRendererCore::maintain_path_scratch_capacity(
                &mut scratch,
                1,
                capacity,
                &mut low_frames,
                &mut low_peak,
            );
        }
        assert_eq!(scratch.capacity(), capacity);
        WgpuRendererCore::maintain_path_scratch_capacity(
            &mut scratch,
            capacity / 2,
            capacity,
            &mut low_frames,
            &mut low_peak,
        );
        assert_eq!(low_frames, 0);
        for _ in 0..INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            WgpuRendererCore::maintain_path_scratch_capacity(
                &mut scratch,
                1,
                capacity,
                &mut low_frames,
                &mut low_peak,
            );
        }
        assert!(scratch.capacity() <= 1024);
        scratch.reserve(8192);
        let capacity = scratch.capacity();
        WgpuRendererCore::maintain_path_scratch_capacity(
            &mut scratch,
            1,
            1024,
            &mut low_frames,
            &mut low_peak,
        );
        assert_eq!(scratch.capacity(), capacity);
        assert_eq!(low_frames, 0);
    }

    #[cfg(target_os = "linux")]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(target_os = "linux")]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    #[cfg(target_os = "linux")]
    fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    #[cfg(target_os = "linux")]
    const RED: [u8; 4] = [255, 0, 0, 255];
    #[cfg(target_os = "linux")]
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    #[cfg(target_os = "linux")]
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_quads_with_distinct_colors() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(image.dimensions(), (64, 32));
        assert_pixel(&image, 8, 16, RED);
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uniforms_follow_resize_alpha_changes_and_new_resource_generations() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 8.0, 8.0, gpui::red().opacity(0.5)));
        let mut path = rectangle_path(16.0, 2.0, 8.0, 8.0);
        path.color = gpui::blue().opacity(0.5).into();
        scene.insert_primitive(path);
        scene.finish();
        for (width, height, transparent, rebuild) in [
            (32, 24, false, false),
            (64, 40, false, false),
            (64, 40, true, false),
            (64, 40, true, true),
            (32, 24, false, false),
        ] {
            let mode = if transparent {
                wgpu::CompositeAlphaMode::PreMultiplied
            } else {
                wgpu::CompositeAlphaMode::Opaque
            };
            if rebuild {
                renderer.core = WgpuRendererCore::new(
                    &renderer.context,
                    renderer.core.atlas.clone(),
                    renderer.core.target_format,
                    mode,
                );
            } else {
                renderer.core.update_alpha_mode(mode);
            }
            renderer.transparent = transparent;
            let alpha = if transparent { 128 } else { 255 };
            for _ in 0..2 {
                let image = renderer.render_scene_to_image(&scene, device_size(width, height))?;
                assert_pixel(&image, 6, 6, [128, 0, 0, alpha]);
                assert_pixel(&image, 20, 6, [0, 0, 128, alpha]);
                assert_pixel(&image, 28, 20, if transparent { [0; 4] } else { BLACK });
            }
            let empty =
                renderer.render_scene_to_image(&Scene::default(), device_size(width, height))?;
            assert_pixel(&empty, 6, 6, if transparent { [0; 4] } else { BLACK });
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn glyph_uniform_changes_refresh_coverage_without_viewport_changes() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        // Asymmetric RGB coverage makes a stale RGB/BGR switch observable.
        let tile = image_tile(&renderer, 0, 1, 1, &[192, 128, 64, 255])?;
        let bounds = solid_quad(0.0, 0.0, 16.0, 16.0, gpui::white()).bounds;
        let mut mono = Scene::default();
        mono.insert_primitive(MonochromeSprite {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::hsla(0.0, 0.0, 0.25, 1.0),
            tile,
            transformation: gpui::TransformationMatrix::default(),
        });
        mono.finish();
        renderer.core.rendering_params.gamma_ratios = get_gamma_correction_ratios(1.0);
        renderer.core.rendering_params.grayscale_enhanced_contrast = 0.0;
        let size = device_size(16, 16);
        let initial = renderer.render_scene_to_image(&mono, size)?;
        renderer.core.rendering_params.gamma_ratios = get_gamma_correction_ratios(2.2);
        let gamma = renderer.render_scene_to_image(&mono, size)?;
        assert_ne!(initial.get_pixel(8, 8), gamma.get_pixel(8, 8));
        renderer.core.rendering_params.grayscale_enhanced_contrast = 1.0;
        let contrast = renderer.render_scene_to_image(&mono, size)?;
        assert_ne!(gamma.get_pixel(8, 8), contrast.get_pixel(8, 8));
        assert_eq!(contrast, renderer.render_scene_to_image(&mono, size)?);
        if renderer.core.dual_source_blending {
            let mut subpixel = Scene::default();
            subpixel.insert_primitive(SubpixelSprite {
                order: 0,
                pad: 0,
                bounds,
                content_mask: ContentMask { bounds },
                color: gpui::white(),
                tile,
                transformation: gpui::TransformationMatrix::default(),
            });
            subpixel.finish();
            let rgb = renderer.render_scene_to_image(&subpixel, size)?;
            renderer.core.is_bgr = true;
            let bgr = renderer.render_scene_to_image(&subpixel, size)?;
            let rgb = rgb.get_pixel(8, 8).0;
            let bgr = bgr.get_pixel(8, 8).0;
            assert!(rgb[0] < rgb[2]);
            assert_eq!([rgb[2], rgb[1], rgb[0], rgb[3]], bgr);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn image_tile(
        renderer: &WgpuHeadlessRenderer,
        id: usize,
        width: i32,
        height: i32,
        bgra: &[u8],
    ) -> anyhow::Result<gpui::AtlasTile> {
        let atlas = renderer.sprite_atlas();
        Ok(atlas
            .get_or_insert_with(
                gpui::RenderImageParams {
                    image_id: gpui::ImageId(id),
                    frame_index: 0,
                }
                .into(),
                &mut || {
                    Ok(Some((
                        device_size(width, height),
                        std::borrow::Cow::Borrowed(bgra),
                    )))
                },
            )?
            .unwrap())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn magnified_images_clamp_to_tile_edges_and_keep_linear_interpolation() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        for (id, (width, height)) in [(1, 1), (1, 4), (4, 1), (2, 2)].into_iter().enumerate() {
            // A red border makes cross-tile sampling visible without depending on
            // the atlas allocator's placement of separate images.
            let mut pixels =
                image::RgbaImage::from_pixel(width + 2, height + 2, image::Rgba([0, 0, 255, 255]));
            for y in 0..height {
                for x in 0..width {
                    let bgra = if x < width / 2 {
                        [0, 255, 0, 255]
                    } else {
                        [255, 0, 0, 255]
                    };
                    pixels.put_pixel(x + 1, y + 1, image::Rgba(bgra));
                }
            }
            let mut tile = image_tile(
                &renderer,
                id,
                (width + 2) as i32,
                (height + 2) as i32,
                pixels.as_raw(),
            )?;
            tile.bounds.origin.x.0 += 1;
            tile.bounds.origin.y.0 += 1;
            tile.bounds.size = device_size(width as i32, height as i32);
            let bounds = solid_quad(0.0, 0.0, 64.0, 32.0, gpui::blue()).bounds;
            let mut scene = Scene::default();
            scene.insert_primitive(PolychromeSprite {
                order: 0,
                pad: 0,
                grayscale: false.into(),
                opacity: 1.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
                tile,
                transformation: gpui::TransformationMatrix::default(),
                source_tile_bounds: tile.bounds,
                effects: gpui::ImageEffects::default(),
            });
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
            let left = if width == 1 { BLUE } else { [0, 255, 0, 255] };
            for y in [0, 16, 31] {
                assert_pixel(&image, 0, y, left);
                assert_pixel(&image, 63, y, BLUE);
            }
            if width == 2 {
                assert_pixel(&image, 31, 16, [0, 131, 124, 255]);
                assert_pixel(&image, 32, 16, [0, 124, 131, 255]);
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn image_effect_scene(tile: gpui::AtlasTile, effects: gpui::ImageEffects) -> Scene {
        let bounds = solid_quad(0.0, 0.0, 64.0, 64.0, gpui::white()).bounds;
        let mut scene = Scene::default();
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
            tile,
            transformation: gpui::TransformationMatrix::default(),
            source_tile_bounds: tile.bounds,
            effects,
        });
        scene.finish();
        scene
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn active_image_effects_ignore_hidden_rgb_without_changing_plain_sampling() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let blue_hidden = image_tile(&renderer, 811, 2, 1, &[0, 0, 255, 255, 255, 0, 0, 0])?;
        let green_hidden = image_tile(&renderer, 812, 2, 1, &[0, 0, 255, 255, 0, 255, 0, 0])?;
        let effects = [
            gpui::ImageEffects {
                linear_fade_end: 1.0,
                ..Default::default()
            },
            gpui::ImageEffects {
                radial_fade_end: 1.0,
                ..Default::default()
            },
            gpui::ImageEffects {
                grain: 0.2,
                grain_scale: 2.0,
                ..Default::default()
            },
            gpui::ImageEffects {
                posterize_levels: 3.0,
                ..Default::default()
            },
        ];
        for effect in effects {
            let blue = renderer.render_scene_to_image(
                &image_effect_scene(blue_hidden, effect),
                device_size(64, 64),
            )?;
            let green = renderer.render_scene_to_image(
                &image_effect_scene(green_hidden, effect),
                device_size(64, 64),
            )?;
            assert_eq!(
                blue.as_raw(),
                green.as_raw(),
                "active effects mixed hidden RGB: {effect:?}"
            );
        }
        // The old plain-image hardware path is deliberately outside this cutover.
        let blue = renderer.render_scene_to_image(
            &image_effect_scene(blue_hidden, Default::default()),
            device_size(64, 64),
        )?;
        let green = renderer.render_scene_to_image(
            &image_effect_scene(green_hidden, Default::default()),
            device_size(64, 64),
        )?;
        assert_ne!(blue.as_raw(), green.as_raw());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn active_image_effect_bilinear_taps_match_premultiplied_reference() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bgra = [
            0, 0, 255, 255, 255, 0, 0, 128, 0, 255, 0, 0, 255, 255, 255, 64,
        ];
        let tile = image_tile(&renderer, 813, 2, 2, &bgra)?;
        // Active, but fully opaque throughout the visible UV domain.
        let effects = gpui::ImageEffects {
            radial_fade_start: 2.0,
            radial_fade_end: 3.0,
            ..Default::default()
        };
        let image = renderer
            .render_scene_to_image(&image_effect_scene(tile, effects), device_size(64, 64))?;
        // Cover one-, two- and four-load paths, including every clamped edge.
        for (x, y) in [
            (0, 0),
            (63, 0),
            (0, 63),
            (63, 63),
            (0, 32),
            (32, 0),
            (63, 32),
            (32, 63),
            (32, 32),
            (16, 47),
        ] {
            let fx = (((x as f32 + 0.5) / 64.0) * 2.0 - 0.5).clamp(0.0, 1.0);
            let fy = (((y as f32 + 0.5) / 64.0) * 2.0 - 0.5).clamp(0.0, 1.0);
            let weights = [
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ];
            let mut expected = [0, 0, 0, 255];
            for (channel, source_channel) in [2, 1, 0].into_iter().enumerate() {
                expected[channel] = weights
                    .iter()
                    .enumerate()
                    .map(|(tap, weight)| {
                        let offset = tap * 4;
                        weight * bgra[offset + source_channel] as f32 * bgra[offset + 3] as f32
                            / 255.0
                    })
                    .sum::<f32>()
                    .round() as u8;
            }
            assert_pixel(&image, x, y, expected);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn active_image_effects_clamp_to_visible_crop_not_full_source() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut bgra = [0, 255, 0, 255].repeat(16);
        for y in 1..3 {
            for x in 1..3 {
                let offset = (y * 4 + x) * 4;
                bgra[offset..offset + 4].copy_from_slice(&[0, 0, 255, 128]);
            }
        }
        let source = image_tile(&renderer, 814, 4, 4, &bgra)?;
        let mut crop = source;
        crop.bounds.origin.x.0 += 1;
        crop.bounds.origin.y.0 += 1;
        crop.bounds.size = device_size(2, 2);
        let effects = gpui::ImageEffects {
            radial_fade_start: 2.0,
            radial_fade_end: 3.0,
            ..Default::default()
        };
        let mut scene = image_effect_scene(crop, effects);
        scene.polychrome_sprites[0].source_tile_bounds = source.bounds;
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for (x, y) in [
            (0, 0),
            (63, 0),
            (0, 63),
            (63, 63),
            (0, 32),
            (32, 0),
            (32, 32),
        ] {
            assert_pixel(&image, x, y, [128, 0, 0, 255]);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_effect_feathers_multiply_source_alpha() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let tile = image_tile(&renderer, 801, 1, 1, &[255, 255, 255, 128])?;
        let scene = image_effect_scene(
            tile,
            gpui::ImageEffects {
                linear_fade_end: 1.0,
                radial_fade_end: 1.0,
                ..Default::default()
            },
        );
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for (x, y) in [(16, 32), (32, 32), (48, 32), (32, 8)] {
            let u = (x as f32 + 0.5) / 64.0;
            let v = (y as f32 + 0.5) / 64.0;
            let smooth = |t: f32| {
                let t = t.clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let radial = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() * 2.0;
            let expected = (128.0 * (1.0 - smooth(u)) * (1.0 - smooth(radial))).round() as u8;
            assert_pixel(&image, x, y, [expected, expected, expected, 255]);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_effect_wave_is_continuous_and_reflects_source_coordinates() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let pixels: Vec<u8> = (0..8).flat_map(|x| [0, 0, x * 32, 255]).collect();
        let tile = image_tile(&renderer, 802, 8, 1, &pixels)?;
        let scene = image_effect_scene(
            tile,
            gpui::ImageEffects {
                wave_amplitude: 96.0,
                wave_frequency: 1.0,
                ..Default::default()
            },
        );
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        // Deliberately cross each source edge repeatedly. Every row is checked
        // against a continuous sine, so a strip-based approximation cannot pass.
        for y in 0..64 {
            for x in [0, 20, 32, 63] {
                let phase = (y as f32 + 0.5) / 64.0 * std::f32::consts::TAU;
                let source = (x as f32 + 0.5) / 8.0 + 12.0 * phase.sin();
                let repeated = ((source - 0.5) / 14.0).rem_euclid(1.0);
                let reflected = 0.5 + (1.0 - (repeated * 2.0 - 1.0).abs()) * 7.0;
                let red = ((reflected - 0.5) * 32.0).round() as u8;
                assert_pixel(&image, x, y, [red, 0, 0, 255]);
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_effect_blur_and_wave_clamp_each_tap_and_ignore_hidden_rgb() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        // Opaque green guard texels represent unrelated atlas content. Hidden
        // blue in transparent pixels must not contaminate the red foreground.
        let mut pixels = [0, 255, 0, 255].repeat(10 * 4);
        for y in 1..3 {
            for x in 1..9 {
                let color = if x < 5 {
                    [0, 0, 255, 255]
                } else {
                    [255, 0, 0, 0]
                };
                let offset = (y * 10 + x) * 4;
                pixels[offset..offset + 4].copy_from_slice(&color);
            }
        }
        let mut tile = image_tile(&renderer, 803, 10, 4, &pixels)?;
        tile.bounds.origin.x.0 += 1;
        tile.bounds.origin.y.0 += 1;
        tile.bounds.size = device_size(8, 2);
        for wave_amplitude in [0.0, 128.0] {
            let scene = image_effect_scene(
                tile,
                gpui::ImageEffects {
                    blur_radius: 16.0,
                    wave_amplitude,
                    wave_frequency: 2.0,
                    ..Default::default()
                },
            );
            let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
            for pixel in image.pixels() {
                assert_eq!(pixel.0[1], 0, "blur read the neighboring atlas tile");
                assert_eq!(pixel.0[2], 0, "hidden transparent RGB leaked through blur");
            }
            assert!(
                image
                    .pixels()
                    .any(|pixel| pixel.0[0] > 8 && pixel.0[0] < 247)
            );
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_preblur_matches_shader_at_native_scale_on_cpu_and_both_gpu_paths() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new_for_msaa_comparison(true)?;
        // Distinct top and left borders expose clamp vs reflect on both axes.
        // BGRA green is hidden behind zero alpha throughout the right half.
        let pixels = image::RgbaImage::from_fn(64, 64, |x, y| {
            image::Rgba(if x >= 32 {
                [0, 255, 0, 0]
            } else if x < 2 {
                [255, 0, 0, 255]
            } else if y < 2 {
                [96, 0, 192, 64]
            } else {
                [0, 0, 255, 160]
            })
        });
        let source = gpui::RenderImage::new([image::Frame::new(pixels)]);
        let upload = |renderer: &WgpuHeadlessRenderer, image: &gpui::RenderImage| {
            image_tile(renderer, image.id.0, 64, 64, image.as_bytes(0).unwrap())
        };
        let tile = upload(&renderer, &source)?;
        // Fractional taps exercise bilinear sampling in the clamp case. Integer
        // tap offsets let the moving wave interpolate the prefiltered samples
        // exactly, apart from the cached frame's 8-bit quantization.
        for (edge, radius, amplitude) in [
            (gpui::ImageBlurEdge::Clamp, 7.5, 0.0),
            (gpui::ImageBlurEdge::Reflect, 8.0, 9.0),
        ] {
            let effects = gpui::ImageEffects {
                wave_amplitude: amplitude,
                wave_frequency: 1.0,
                ..Default::default()
            };
            let direct = image_effect_scene(
                tile,
                gpui::ImageEffects {
                    blur_radius: radius,
                    ..effects
                },
            );
            let filtered = source.blurred_frame(0, radius, edge).unwrap();
            let cpu = image_effect_scene(upload(&renderer, &filtered)?, effects);
            let params = gpui::RenderBlurredImageParams::new(
                gpui::RenderImageParams {
                    image_id: source.id,
                    frame_index: 0,
                },
                radius,
                edge,
            )
            .unwrap();
            let key = gpui::AtlasKey::from(params.clone());
            let size = device_size(64, 64);
            // Removal retires the previous tile, so render each path before the next.
            let render_gpu = |renderer: &mut WgpuHeadlessRenderer, separable| {
                renderer.core.atlas.set_separable_preblur(separable);
                renderer.sprite_atlas().remove(&key);
                // Releasing the source must not drop one that was already cached.
                let tile = renderer
                    .sprite_atlas()
                    .get_or_insert_blurred_image(params.clone(), false, &mut || {
                        anyhow::bail!("the source frame is already cached")
                    })?
                    .unwrap();
                assert!(
                    renderer
                        .sprite_atlas()
                        .contains(&params.source.clone().into())
                );
                renderer.render_scene_to_image(&image_effect_scene(tile, effects), size)
            };
            let separable = render_gpu(&mut renderer, true)?;
            let single_pass = render_gpu(&mut renderer, false)?;
            let direct = renderer.render_scene_to_image(&direct, size)?;
            let cpu = renderer.render_scene_to_image(&cpu, size)?;
            assert_pixel(&direct, 16, 32, [160, 0, 0, 160]);
            assert_pixel(&direct, 56, 32, [0, 0, 0, 0]);
            assert!((1..160).contains(&direct.get_pixel(32, 32).0[3]));
            for (x, y, expected) in direct.enumerate_pixels() {
                // Both cached frames carry 8-bit quantization; they differ only in rounding.
                for (name, image) in [
                    ("cpu", &cpu),
                    ("separable", &separable),
                    ("single pass", &single_pass),
                ] {
                    let actual = image.get_pixel(x, y);
                    assert!(
                        actual
                            .0
                            .iter()
                            .zip(expected.0)
                            .all(|(a, b)| a.abs_diff(b) <= 2),
                        "wave amplitude {amplitude} at ({x}, {y}): {name} {actual:?}, shader {expected:?}"
                    );
                }
                for gpu in [&separable, &single_pass] {
                    let (cpu, gpu) = (cpu.get_pixel(x, y), gpu.get_pixel(x, y));
                    assert!(
                        cpu.0.iter().zip(gpu.0).all(|(a, b)| a.abs_diff(b) <= 1),
                        "wave amplitude {amplitude} at ({x}, {y}): cpu {cpu:?}, gpu {gpu:?}"
                    );
                }
            }
        }
        // Released on request when only the blur cached it; the blurred frame
        // still renders and dropping the image still releases it.
        let other = gpui::RenderImage::new([image::Frame::new(image::RgbaImage::from_pixel(
            8,
            8,
            image::Rgba([0, 0, 255, 255]),
        ))]);
        let frame = gpui::RenderImageParams {
            image_id: other.id,
            frame_index: 0,
        };
        let params =
            gpui::RenderBlurredImageParams::new(frame.clone(), 2.0, gpui::ImageBlurEdge::Clamp)
                .unwrap();
        let atlas = renderer.sprite_atlas();
        let tile = atlas
            .get_or_insert_blurred_image(params.clone(), false, &mut || {
                Ok(Some((device_size(8, 8), other.as_bytes(0).unwrap().into())))
            })?
            .unwrap();
        assert!(!atlas.contains(&frame.clone().into()));
        let image = renderer.render_scene_to_image(
            &image_effect_scene(tile, gpui::ImageEffects::default()),
            device_size(64, 64),
        )?;
        // RenderImage bytes are BGRA, so the uniform frame is opaque red.
        assert_pixel(&image, 32, 32, [255, 0, 0, 255]);
        atlas.remove(&frame.into());
        assert!(!atlas.contains(&params.into()));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_effect_quantization_and_paper_grain_are_composable_and_stable() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let tile = image_tile(&renderer, 804, 1, 1, &[110, 110, 110, 255])?;
        let effects = gpui::ImageEffects {
            posterize_levels: 3.0,
            ..Default::default()
        };
        let flat = image_effect_scene(tile, effects);
        let image = renderer.render_scene_to_image(&flat, device_size(64, 64))?;
        assert_pixel(&image, 32, 32, [128, 128, 128, 255]);
        let paper = image_effect_scene(
            tile,
            gpui::ImageEffects {
                grain: 0.2,
                grain_scale: 2.0,
                ..effects
            },
        );
        let first = renderer.render_scene_to_image(&paper, device_size(64, 64))?;
        let replay = renderer.render_scene_to_image(&paper, device_size(64, 64))?;
        assert_eq!(first.as_raw(), replay.as_raw());
        assert!(first.pixels().any(|pixel| pixel.0[0] < 120));
        assert!(first.pixels().any(|pixel| pixel.0[0] > 136));
        assert_eq!(first.get_pixel(0, 0), first.get_pixel(1, 1));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn render_white_image_coverage(
        renderer: &mut WgpuHeadlessRenderer,
        width: f32,
        height: f32,
        radius: f32,
        transformation: gpui::TransformationMatrix,
    ) -> anyhow::Result<image::RgbaImage> {
        let tile = image_tile(renderer, 0, 1, 1, &[255, 255, 255, 255])?;
        let bounds = solid_quad(0.0, 0.0, width, height, gpui::white()).bounds;
        let mut scene = Scene::default();
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.0,
            bounds,
            content_mask: ContentMask {
                bounds: solid_quad(0.0, 0.0, 32.0, 32.0, gpui::white()).bounds,
            },
            corner_radii: Corners {
                top_left: radius.into(),
                top_right: radius.into(),
                bottom_right: radius.into(),
                bottom_left: radius.into(),
            },
            tile,
            transformation,
            source_tile_bounds: tile.bounds,
            effects: gpui::ImageEffects::default(),
        });
        scene.finish();
        renderer.render_scene_to_image(&scene, device_size(32, 32))
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_edge_coverage_is_in_screen_pixels() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        // Each local rectangle becomes the same screen-aligned 32x32 square.
        // In particular, scale 4 must not darken x=0/1 to 159/223.
        for (width, height, rotation_scale, translation) in [
            (32.0, 32.0, [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]),
            (8.0, 8.0, [[4.0, 0.0], [0.0, 4.0]], [0.0, 0.0]),
            (8.0, 16.0, [[4.0, 0.0], [0.0, 2.0]], [0.0, 0.0]),
            (8.0, 16.0, [[0.0, -2.0], [4.0, 0.0]], [32.0, 0.0]),
        ] {
            let image = render_white_image_coverage(
                &mut renderer,
                width,
                height,
                0.0,
                gpui::TransformationMatrix {
                    rotation_scale,
                    translation,
                },
            )?;
            for y in 0..32 {
                for x in 0..32 {
                    assert_pixel(&image, x, y, [255, 255, 255, 255]);
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rounded_image_coverage_is_invariant_under_scale_and_rotation() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let reference = render_white_image_coverage(
            &mut renderer,
            32.0,
            32.0,
            8.0,
            gpui::TransformationMatrix::default(),
        )?;
        assert_pixel(&reference, 0, 0, BLACK);
        assert_pixel(&reference, 16, 0, [255, 255, 255, 255]);
        let corner_coverage = reference.get_pixel(2, 2).0;
        assert!(
            (170..=205).contains(&corner_coverage[0]),
            "rounded corner must retain partial coverage: {corner_coverage:?}"
        );
        for (rotation_scale, translation) in [
            ([[4.0, 0.0], [0.0, 4.0]], [0.0, 0.0]),
            ([[0.0, -4.0], [4.0, 0.0]], [32.0, 0.0]),
        ] {
            let image = render_white_image_coverage(
                &mut renderer,
                8.0,
                8.0,
                2.0,
                gpui::TransformationMatrix {
                    rotation_scale,
                    translation,
                },
            )?;
            for y in 0..32 {
                for x in 0..32 {
                    assert_pixel(&image, x, y, reference.get_pixel(x, y).0);
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn rectangle_path(x: f32, y: f32, width: f32, height: f32) -> Path<ScaledPixels> {
        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(x), gpui::px(y)));
        builder.line_to(gpui::point(gpui::px(x + width), gpui::px(y)));
        builder.line_to(gpui::point(gpui::px(x + width), gpui::px(y + height)));
        builder.line_to(gpui::point(gpui::px(x), gpui::px(y + height)));
        builder.close();
        let mut path = builder.build().unwrap().scale(1.0);
        path.content_mask = ContentMask {
            bounds: path.bounds,
        };
        path
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn isolated_translucent_paths_use_source_over_alpha_not_addition() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bounds = solid_quad(0., 0., 64., 64., gpui::white()).bounds;
        let mut scene = Scene::default();
        scene.insert_filter(gpui::SceneFilter::BeginEdgeFade {
            bounds,
            clip: bounds,
            width: 16.,
        });
        for color in [gpui::red(), gpui::blue()] {
            let mut path = rectangle_path(0., 0., 64., 64.);
            path.color = gpui::Background::from(color).opacity(0.5);
            scene.insert_primitive(path);
        }
        scene.insert_filter(gpui::SceneFilter::EndEdgeFade);
        scene.finish();
        let size = device_size(64, 64);
        renderer.ensure_render_target(size)?;
        let view = renderer.render_target.as_ref().unwrap().view.clone();
        renderer
            .core
            .render_frame(&scene, &view, size, false, wgpu::Color::TRANSPARENT)?;
        let image = renderer.read_image()?;
        assert_pixel(&image, 32, 32, [64, 0, 128, 192]);
        let edge = image.get_pixel(32, 8).0;
        assert!(edge[3] > 0 && edge[3] < 192);
        assert!(
            edge[0] <= edge[3] && edge[2] <= edge[3],
            "non-premultiplied edge: {edge:?}"
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn assert_no_path_intermediates(renderer: &WgpuHeadlessRenderer) {
        assert!(renderer.core.resources.msaa_scratch.is_none());
    }

    #[cfg(target_os = "linux")]
    fn exercise_path_intermediate_lifecycle(multisampled: bool) -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        if multisampled {
            anyhow::ensure!(
                renderer.core.rendering_params.path_sample_count > 1,
                "the MSAA lifecycle regression requires a multisampling-capable adapter"
            );
        } else {
            let core = &mut renderer.core;
            core.rendering_params.path_sample_count = 1;
            core.resources.pipelines = WgpuRendererCore::create_pipelines(
                &core.resources.device,
                &core.resources.bind_group_layouts,
                core.target_format,
                wgpu::CompositeAlphaMode::Opaque,
                1,
                core.dual_source_blending,
                core.uses_webgl_instance_data,
            );
        }

        // Upload an atlas tile immediately before a pathless frame: its sprite
        // must still appear even when no intermediate textures are needed.
        let tile = image_tile(&renderer, 21, 1, 1, &[255, 0, 0, 255])?;
        let bounds = solid_quad(0.0, 0.0, 32.0, 16.0, gpui::blue()).bounds;
        let background = PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
            tile,
            transformation: gpui::TransformationMatrix::default(),
            source_tile_bounds: tile.bounds,
            effects: gpui::ImageEffects::default(),
        };
        let mut no_path_scene = Scene::default();
        no_path_scene.insert_primitive(background);
        no_path_scene.finish();

        let mut path = rectangle_path(0.0, 0.0, 16.0, 16.0);
        path.color = gpui::red().into();
        let mut path_scene = Scene::default();
        path_scene.insert_primitive(background);
        path_scene.insert_primitive(path.clone());
        path_scene.insert_primitive(solid_quad(8.0, 0.0, 4.0, 16.0, gpui::blue()));
        path_scene.finish();

        Arc::make_mut(&mut path.vertices).clear();
        let mut empty_path_scene = Scene::default();
        empty_path_scene.insert_primitive(background);
        empty_path_scene.insert_primitive(path);
        empty_path_scene.finish();
        assert_eq!(empty_path_scene.paths.len(), 1);

        let size = device_size(32, 16);
        for scene in [&no_path_scene, &empty_path_scene] {
            let image = renderer.render_scene_to_image(scene, size)?;
            assert_no_path_intermediates(&renderer);
            assert_pixel(&image, 4, 8, BLUE);
        }

        renderer.render_scene(&path_scene, size)?;
        let resources = &renderer.core.resources;
        let pair = resources.msaa_scratch.as_ref().unwrap();
        let first_texture = pair._resolved.clone();
        let first_msaa = pair._msaa.clone();
        assert_eq!(first_texture.sample_count(), 1);
        assert_eq!(first_msaa.is_some(), multisampled);
        assert_eq!(pair.msaa.is_some(), multisampled);
        if let Some(texture) = &first_msaa {
            assert_eq!(
                texture.sample_count(),
                renderer.core.rendering_params.path_sample_count
            );
        }

        // Keep an encoded use of the old attachments unsubmitted across release.
        // Calling destroy() rather than dropping renderer ownership would make
        // this later submission invalid, including for the MSAA attachment.
        let mut deferred = resources.device.create_command_encoder(&Default::default());
        {
            let resolved = &pair.resolved;
            let msaa = pair.msaa.as_ref();
            let _pass = deferred.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa.unwrap_or(resolved),
                    resolve_target: msaa.map(|_| resolved),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            });
        }
        let deferred = deferred.finish();

        renderer.render_scene(&path_scene, size)?;
        let pair = renderer.core.resources.msaa_scratch.as_ref().unwrap();
        assert_eq!(&pair._resolved, &first_texture);
        assert_eq!(pair._msaa, first_msaa);
        renderer.render_scene(&empty_path_scene, size)?;
        assert_no_path_intermediates(&renderer);
        renderer.core.resources.queue.submit([deferred]);
        let image = renderer.read_image()?;
        assert_pixel(&image, 4, 8, BLUE);

        let resized = device_size(40, 24);
        renderer.render_scene(&no_path_scene, resized)?;
        assert_no_path_intermediates(&renderer);
        let image = renderer.render_scene_to_image(&path_scene, resized)?;
        let resources = &renderer.core.resources;
        let pair = resources.msaa_scratch.as_ref().unwrap();
        let restored = &pair._resolved;
        assert_ne!(restored, &first_texture);
        assert!(restored.width() >= 16 && restored.width() <= resized.width.0 as u32);
        assert!(restored.height() >= 16 && restored.height() <= resized.height.0 as u32);
        assert_eq!(pair._msaa.is_some(), multisampled);
        if let Some(texture) = &pair._msaa {
            assert_ne!(Some(texture), first_msaa.as_ref());
            assert_eq!(
                (texture.width(), texture.height()),
                (restored.width(), restored.height())
            );
        }
        assert_pixel(&image, 4, 8, RED);
        assert_pixel(&image, 10, 8, BLUE);
        assert_pixel(&image, 20, 8, BLUE);
        assert_pixel(&image, 39, 23, BLACK);
        renderer.render_scene(&no_path_scene, resized)?;
        assert_no_path_intermediates(&renderer);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn path_intermediate_textures_follow_single_sample_draw_demand() -> anyhow::Result<()> {
        exercise_path_intermediate_lifecycle(false)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn path_intermediate_textures_follow_msaa_draw_demand() -> anyhow::Result<()> {
        exercise_path_intermediate_lifecycle(true)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn empty_instance_classes_do_not_exhaust_a_capped_frame() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let capacity = std::mem::size_of::<Quad>() as u64;
        renderer.core.replace_instance_data(capacity);
        renderer.core.max_instance_data_size = capacity;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::red()));
        scene.finish();
        let size = device_size(16, 16);
        for _ in 0..2 {
            let image = renderer.render_scene_to_image(&scene, size)?;
            assert_pixel(&image, 8, 8, RED);
            let empty = renderer.render_scene_to_image(&Scene::default(), size)?;
            assert_pixel(&empty, 8, 8, BLACK);
        }
        // A genuinely oversized nonempty upload still fails, then a valid frame recovers.
        scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::blue()));
        scene.finish();
        assert!(renderer.render_scene_no_readback(&scene, size).is_err());
        scene.clear();
        scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::blue()));
        scene.finish();
        assert_pixel(&renderer.render_scene_to_image(&scene, size)?, 8, 8, BLUE);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sparse_instance_classes_preserve_old_allocations_and_retire_atlas_bindings()
    -> anyhow::Result<()> {
        for texture_transport in [false, true] {
            let mut renderer = WgpuHeadlessRenderer::new()?;
            if texture_transport {
                renderer.core.use_webgl_instance_data_for_test();
            }
            renderer.core.replace_instance_data(256);
            let capacity = renderer.core.instance_data_capacity;
            let tile = image_tile(&renderer, 987, 1, 1, &[255, 0, 0, 255])?;
            let bounds = solid_quad(16.0, 0.0, 16.0, 16.0, gpui::blue()).bounds;
            let mut scene = Scene::default();
            // Fill the initial allocation with quads, so the later sprite class
            // must roll onto a replacement while the quad binding stays live.
            for _ in 0..capacity / std::mem::size_of::<Quad>() as u64 {
                scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::red()));
            }
            scene.insert_primitive(PolychromeSprite {
                order: 0,
                pad: 0,
                grayscale: false.into(),
                opacity: 1.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
                tile,
                transformation: gpui::TransformationMatrix::default(),
                source_tile_bounds: tile.bounds,
                effects: gpui::ImageEffects::default(),
            });
            scene.finish();
            let size = device_size(32, 16);
            for _ in 0..2 {
                let image = renderer.render_scene_to_image(&scene, size)?;
                assert_pixel(&image, 8, 8, RED);
                assert_pixel(&image, 24, 8, BLUE);
                renderer.render_scene_no_readback(&Scene::default(), size)?;
                assert!(renderer.core.resources.atlas_texture_bind_groups.is_empty());
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn webgl_texture_rows_and_padded_sprites_preserve_pixels_across_rollover() -> anyhow::Result<()>
    {
        for sprite_count in [3, 5] {
            let mut renderer = WgpuHeadlessRenderer::new()?;
            renderer.core.use_webgl_instance_data_for_test();
            // Eleven texels per row forces quad records across rows. Three
            // sprites start partway through a row and end in a padded texel;
            // five instead force rollover while the quad binding remains live.
            let resources = &mut renderer.core.resources;
            let (allocation, capacity) = WgpuRendererCore::create_instance_texture(
                &resources.device,
                &resources.bind_group_layouts.instances,
                11 * 11 * INSTANCE_TEXTURE_TEXEL_SIZE,
                11,
            );
            resources.instance_data = allocation;
            renderer.core.instance_data_capacity = capacity;
            let tile = image_tile(&renderer, 988, 1, 1, &[255, 0, 0, 255])?;
            let mut scene = Scene::default();
            for index in 0..6 {
                let color = if index % 2 == 0 {
                    gpui::red()
                } else {
                    gpui::blue()
                };
                scene.insert_primitive(solid_quad(index as f32 * 16., 0., 16., 16., color));
            }
            for index in 0..sprite_count {
                let bounds = solid_quad(index as f32 * 16., 16., 16., 16., gpui::blue()).bounds;
                scene.insert_primitive(PolychromeSprite {
                    order: 0,
                    pad: 0,
                    grayscale: false.into(),
                    opacity: 1.0,
                    bounds,
                    content_mask: ContentMask { bounds },
                    corner_radii: Corners::default(),
                    tile,
                    transformation: gpui::TransformationMatrix::default(),
                    source_tile_bounds: tile.bounds,
                    effects: gpui::ImageEffects::default(),
                });
            }
            scene.finish();
            for _ in 0..2 {
                let image = renderer.render_scene_to_image(&scene, device_size(96, 32))?;
                for index in 0..6 {
                    assert_pixel(
                        &image,
                        index * 16 + 8,
                        8,
                        if index % 2 == 0 { RED } else { BLUE },
                    );
                }
                for index in 0..6 {
                    assert_pixel(
                        &image,
                        index * 16 + 8,
                        24,
                        if index < sprite_count { BLUE } else { BLACK },
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn water_uniform_slots_match_independent_panels_after_replay_and_clear() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(96, 32);
        let panels = std::array::from_fn::<_, 3, _>(|index| {
            let bounds = solid_quad(index as f32 * 32.0, 0.0, 32.0, 24.0, gpui::red()).bounds;
            gpui::CgWaterDraw {
                bounds,
                clip: bounds,
                opacity: 1.0,
                params: gpui::CgWaterParams {
                    phase: index as f32 * 0.23,
                    amplitude: 0.8,
                    highlight: 0.8,
                    light_mode: index % 2 == 0,
                    style: gpui::CgWaterStyle::Perspective,
                },
            }
        });
        let mut references = Vec::new();
        let mut combined = Scene::default();
        for panel in panels {
            let mut single = Scene::default();
            single.insert_cg_water(panel);
            single.finish();
            references.push(renderer.render_scene_to_image(&single, size)?);
            combined.insert_cg_water(panel);
            // Interspersed non-water batches must not consume a uniform slot.
            combined.insert_primitive(solid_quad(0.0, 28.0, 96.0, 4.0, gpui::red()));
        }
        combined.finish();
        let mut replay = Scene::default();
        replay.replay(0..combined.len(), &combined);
        replay.finish();
        for scene in [&combined, &replay] {
            renderer.render_scene_no_readback(&Scene::default(), size)?;
            let image = renderer.render_scene_to_image(scene, size)?;
            for (index, reference) in references.iter().enumerate() {
                for y in 0..24 {
                    for x in index as u32 * 32..(index as u32 + 1) * 32 {
                        assert_eq!(image.get_pixel(x, y), reference.get_pixel(x, y));
                    }
                }
            }
            assert_pixel(&image, 8, 30, RED);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn instance_data_reclaims_sustained_low_demand_without_invalidating_draws() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let minimum = renderer.core.minimum_instance_data_capacity;
        anyhow::ensure!(
            renderer.core.max_instance_data_size >= minimum * 4,
            "instance lifecycle regression requires room for four initial allocations"
        );
        let mut path = rectangle_path(2.0, 2.0, 8.0, 8.0);
        path.color = gpui::red().into();
        let mut small_scene = Scene::default();
        small_scene.insert_primitive(path.clone());
        small_scene.finish();

        // Retain the rectangle, padding with degenerate triangles to exercise
        // actual path uploads without turning the test into a fill-rate benchmark.
        let vertex_size = std::mem::size_of::<PathRasterizationVertex>() as u64;
        let mut medium_path = path.clone();
        let medium_vertices = (minimum * 3 / 4 / vertex_size).next_multiple_of(3) as usize;
        Arc::make_mut(&mut medium_path.vertices).resize(medium_vertices, path.vertices[0].clone());
        let mut medium_scene = Scene::default();
        medium_scene.insert_primitive(medium_path);
        medium_scene.finish();
        let heavy_vertices = (minimum * 2 / vertex_size + 3).next_multiple_of(3) as usize;
        let padding_vertex = path.vertices[0].clone();
        Arc::make_mut(&mut path.vertices).resize(heavy_vertices, padding_vertex);
        let mut heavy_scene = Scene::default();
        heavy_scene.insert_primitive(path);
        heavy_scene.finish();

        let size = device_size(16, 16);
        renderer.render_scene(&heavy_scene, size)?;
        let grown_capacity = renderer.core.instance_data_capacity;
        assert!(grown_capacity >= minimum * 4);
        let grown_path_capacity = renderer.core.path_vertices.capacity();
        assert!(grown_path_capacity >= heavy_vertices);
        assert!(renderer.core.path_vertices.is_empty());
        for _ in 1..INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            renderer.render_scene(&small_scene, size)?;
        }
        assert_eq!(renderer.core.instance_data_capacity, grown_capacity);
        assert_eq!(renderer.core.path_vertices.capacity(), grown_path_capacity);

        // A large path upload must reset the streak even though the non-path
        // primitive arrays remain empty and their own instance usage is tiny.
        renderer.render_scene(&heavy_scene, size)?;
        assert_eq!(renderer.core.low_instance_data_frames, 0);
        assert_eq!(renderer.core.low_path_vertex_frames, 0);
        renderer.render_scene(&medium_scene, size)?;
        for _ in 2..INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            renderer.render_scene(&small_scene, size)?;
        }
        assert_eq!(renderer.core.instance_data_capacity, grown_capacity);
        renderer.render_scene(&small_scene, size)?;
        assert_eq!(renderer.core.instance_data_capacity, minimum * 2);
        let image = renderer.read_image()?;
        assert_pixel(&image, 4, 4, RED);

        for _ in 1..INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            renderer.render_scene(&small_scene, size)?;
        }
        assert_eq!(renderer.core.instance_data_capacity, minimum * 2);
        renderer.render_scene(&small_scene, size)?;
        assert_eq!(renderer.core.instance_data_capacity, minimum);
        assert!(renderer.core.path_vertices.capacity() <= 1024);
        let image = renderer.read_image()?;
        assert_pixel(&image, 4, 4, RED);
        assert_pixel(&image, 0, 0, BLACK);
        let image = renderer.render_scene_to_image(&small_scene, size)?;
        assert_pixel(&image, 4, 4, RED);

        let image = renderer.render_scene_to_image(&heavy_scene, size)?;
        assert!(renderer.core.instance_data_capacity > minimum);
        assert!(renderer.core.path_vertices.capacity() >= heavy_vertices);
        assert_pixel(&image, 4, 4, RED);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn scaled_paths_replay_sorted_layers_across_reused_raster_batches() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut logical = Path::new(gpui::point(gpui::px(0.), gpui::px(0.)));
        for (x, y) in [(8., 0.), (8., 8.), (0., 8.), (0., 0.)] {
            logical.line_to(gpui::point(gpui::px(x), gpui::px(y)));
        }
        let mut scaled = logical.scale(2.);
        scaled.color = Background::from(gpui::blue()).opacity(0.5);
        scaled.content_mask.bounds = solid_quad(4., 0., 8., 16., gpui::blue()).bounds;
        let mut plain = rectangle_path(16., 0., 16., 16.);
        plain.color = gpui::red().into();
        let bounds = solid_quad(0., 0., 32., 16., gpui::blue()).bounds;
        let mut source = Scene::default();
        source.push_layer(bounds);
        source.push_layer(bounds);
        source.insert_primitive(solid_quad(24., 0., 4., 16., gpui::blue()));
        source.push_layer(bounds);
        source.insert_primitive(scaled);
        source.pop_layer();
        source.pop_layer();
        source.insert_primitive(plain);
        source.pop_layer();
        source.finish();
        assert_eq!(source.paths[0].id.0, 1);
        assert_eq!(source.paths[1].id.0, 0);
        assert_eq!(
            source
                .batches()
                .filter(|batch| matches!(batch, PrimitiveBatch::Paths(_)))
                .count(),
            2
        );
        let mut replayed = Scene::default();
        replayed.insert_primitive(solid_quad(36., 0., 4., 16., gpui::red()));
        replayed.replay(0..source.len(), &source);
        replayed.finish();
        let image = renderer.render_scene_to_image(&source, device_size(40, 16))?;
        assert_pixel(&image, 8, 8, [0, 0, 128, 255]);
        assert_pixel(&image, 18, 8, RED);
        assert_pixel(&image, 26, 8, BLUE);
        let scratch = renderer.core.path_vertices.as_ptr();
        let sprite_scratch = renderer.core.path_sprites.as_ptr();
        source.clear();
        for _ in 0..2 {
            let image = renderer.render_scene_to_image(&replayed, device_size(40, 16))?;
            assert_pixel(&image, 2, 8, BLACK);
            assert_pixel(&image, 8, 8, [0, 0, 128, 255]);
            assert_pixel(&image, 14, 8, BLACK);
            assert_pixel(&image, 18, 8, RED);
            assert_pixel(&image, 26, 8, BLUE);
            assert_pixel(&image, 30, 8, RED);
            assert_pixel(&image, 38, 8, RED);
            assert_eq!(renderer.core.path_vertices.as_ptr(), scratch);
            assert_eq!(renderer.core.path_sprites.as_ptr(), sprite_scratch);
            assert!(renderer.core.path_sprites.is_empty());
            assert!(renderer.core.path_vertices.is_empty());
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn image_rotation_keeps_rounding_local_mask_screen_space_and_scene_order() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let tile = image_tile(&renderer, 2, 8, 8, &[0, 0, 255, 255].repeat(64))?;
        let bounds = solid_quad(0.0, 0.0, 16.0, 8.0, gpui::red()).bounds;
        let transformation = gpui::TransformationMatrix {
            rotation_scale: [[0.0, -1.0], [1.0, 0.0]],
            translation: [16.0, 0.0],
        };
        assert_eq!(
            transformation.apply_bounds(bounds),
            solid_quad(8.0, 0.0, 8.0, 16.0, gpui::red()).bounds
        );
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(8.0, 10.0, 8.0, 6.0, gpui::blue()));
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.0,
            bounds,
            content_mask: ContentMask {
                bounds: solid_quad(10.0, 0.0, 6.0, 16.0, gpui::red()).bounds,
            },
            corner_radii: Corners {
                top_left: 4.0.into(),
                top_right: 4.0.into(),
                bottom_right: 4.0.into(),
                bottom_left: 4.0.into(),
            },
            tile,
            transformation,
            source_tile_bounds: tile.bounds,
            effects: gpui::ImageEffects::default(),
        });
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(16, 16))?;
        assert_pixel(&image, 12, 12, RED);
        assert_pixel(&image, 9, 8, BLACK);
        assert_pixel(&image, 15, 0, BLACK);
        assert_pixel(&image, 4, 4, BLACK);
        Ok(())
    }

    #[test]
    fn sprite_layout_matches_shader_offsets() {
        assert_eq!(
            std::mem::offset_of!(PolychromeSprite, transformation),
            24 * 4
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_captures_each_requested_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 4.0, 3.0, gpui::red()));
        scene.finish();

        // 13 px rows are 52 bytes, forcing readback to strip copy-row padding.
        let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert_pixel(&image, 0, 0, BLACK);
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 12, 6, BLACK);

        let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
        assert_eq!(image.dimensions(), (17, 9));
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 16, 8, BLACK);

        let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert!(image.pixels().all(|pixel| pixel.0 == BLACK));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_rejects_invalid_sizes() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let too_large = renderer.core.max_texture_size as i32 + 1;

        for size in [
            device_size(0, 8),
            device_size(8, 0),
            device_size(-1, 8),
            device_size(too_large, 8),
        ] {
            assert!(
                renderer.render_scene(&Scene::default(), size).is_err(),
                "{size:?} should be rejected"
            );
            assert!(
                renderer
                    .render_scene_to_image(&Scene::default(), size)
                    .is_err(),
                "{size:?} should be rejected"
            );
        }

        // Rejection must leave the renderer usable.
        let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
        assert_eq!(image.dimensions(), (4, 4));
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn scene_filter_shader_is_valid_wgsl() {
        validate_wgsl(
            include_str!("scene_filters.wgsl"),
            naga::valid::Capabilities::empty(),
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathRasterizationVertex>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathSprite>(), 8 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 46 * 4);
        assert_eq!(std::mem::size_of::<gpui::ImageEffects>(), 12 * 4);
        assert_eq!(
            std::mem::offset_of!(PolychromeSprite, source_tile_bounds),
            30 * 4
        );
        assert_eq!(std::mem::offset_of!(PolychromeSprite, effects), 34 * 4);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                1,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
            ]
        );
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn rejected_native_path_transport_releases_msaa_scratch_and_recovers() -> anyhow::Result<()> {
        for warmed in [false, true] {
            let mut renderer = WgpuHeadlessRenderer::new()?;
            let target = device_size(128, 96);
            let mut recovered = Scene::default();
            let mut path = rectangle_path(4.0, 4.0, 8.0, 8.0);
            path.color = gpui::red().into();
            recovered.insert_primitive(path);
            recovered.finish();
            if warmed {
                let initial = renderer.render_scene_to_image(&recovered, target)?;
                assert_pixel(&initial, 8, 8, RED);
                assert!(renderer.msaa_attachment_stats().0.is_some());
            }
            renderer.core.material_ranges.reserve(8192);
            renderer.core.native_rasters.reserve(8192);
            // Exceed the real transport limit without a large attachment or a
            // driver-specific limit; exercise both cold and already-used scratch.
            renderer.core.max_instance_data_size = renderer.core.instance_data_capacity;
            let mut path = rectangle_path(0.0, 0.0, 128.0, 96.0);
            let count = (renderer.core.max_instance_data_size
                / std::mem::size_of::<PathRasterizationVertex>() as u64
                + 3)
            .next_multiple_of(3) as usize;
            let vertex = path.vertices[0].clone();
            Arc::make_mut(&mut path.vertices).resize(count, vertex);
            let mut rejected = Scene::default();
            rejected.insert_primitive(path);
            rejected.finish();
            assert!(
                renderer
                    .render_scene_no_readback(&rejected, target)
                    .is_err()
            );
            let previous_allocations = u64::from(warmed);
            assert_eq!(
                renderer.msaa_attachment_stats(),
                (None, previous_allocations),
                "a rejected native upload must not allocate or retain an attachment"
            );
            assert_eq!(renderer.core.material_ranges.capacity(), 0);
            assert_eq!(renderer.core.native_rasters.capacity(), 0);
            let image = renderer.render_scene_to_image(&recovered, target)?;
            assert_pixel(&image, 8, 8, RED);
            let (extent, allocations) = renderer.msaa_attachment_stats();
            let (width, height) = extent.expect("visible paths allocate scratch");
            assert!(width >= 8 && height >= 8 && width <= 32 && height <= 32);
            assert_eq!(allocations, previous_allocations + 1);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rejected_material_composite_rollover_does_not_allocate_msaa_scratch() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let capacity = renderer.core.instance_data_alignment.max(32) * 8;
        renderer.core.replace_instance_data(capacity);
        renderer.core.max_instance_data_size = capacity;
        let frame = gpui::GpuFrame::rectangles(
            &[gpui::GpuRectangle {
                bounds: [0.0, 0.0, 1.0, 1.0],
                palette_range: [0.0, 0.0],
            }],
            gpui::GpuPalette::new(&[[1.0, 0.0, 0.0, 0.5]], 1)?,
            gpui::GpuRectangleParams::default(),
            gpui::GpuLimits {
                max_rectangles: 1,
                max_palette_colors: 1,
                ..Default::default()
            },
        )?;
        let bounds = solid_quad(4.0, 4.0, 16.0, 16.0, gpui::red()).bounds;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::blue()));
        for _ in 0..8 {
            scene.insert_primitive(gpui::GpuDraw {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                scale_factor: 1.0,
                opacity: 1.0,
                source: gpui::GpuSource::Fixed(frame.clone()),
            });
        }
        scene.finish();
        // Every composite fits individually. Existing ordinary instance data
        // plus all eight ordered composites together exhaust the capped slab.
        assert!(
            renderer
                .render_scene_no_readback(&scene, device_size(32, 32))
                .is_err()
        );
        assert_eq!(renderer.msaa_attachment_stats(), (None, 0));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn frame_planning_storage_reclaims_sustained_low_demand() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.core.material_ranges.reserve(8192);
        renderer.core.native_rasters.reserve(8192);
        let mut scene = Scene::default();
        let mut path = rectangle_path(4.0, 4.0, 8.0, 8.0);
        path.color = gpui::red().into();
        scene.insert_primitive(path);
        scene.finish();
        for _ in 0..INSTANCE_DATA_SHRINK_DELAY_FRAMES {
            renderer.render_scene_no_readback(&scene, device_size(16, 16))?;
        }
        assert!(renderer.core.material_ranges.capacity() <= 1024);
        assert!(renderer.core.native_rasters.capacity() <= 1024);
        let image = renderer.render_scene_to_image(&scene, device_size(16, 16))?;
        assert_pixel(&image, 8, 8, RED);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn local_native_paths_preserve_packed_batch_sprite_multiplicity() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        for same_order in [false, true] {
            let mut scene = Scene::default();
            if same_order {
                scene.push_layer(solid_quad(0.0, 0.0, 96.0, 80.0, gpui::black()).bounds);
            }
            // Explicit full-intensity primaries, not named green's .25 lightness.
            let colors: [Hsla; 2] = [gpui::rgb(0xff0000).into(), gpui::rgb(0x00ff00).into()];
            for color in colors {
                let mut path = rectangle_path(24.25, 32.5, 16.0, 16.0);
                path.color = Hsla { a: 0.5, ..color }.into();
                scene.insert_primitive(path);
            }
            if same_order {
                scene.pop_layer();
            }
            scene.finish();
            assert_eq!(scene.paths[0].order == scene.paths[1].order, same_order);
            let image = renderer.render_scene_to_image(&scene, device_size(96, 80))?;
            // Packed samples contain red(.5) then green(.5). A same-order batch
            // composites that result twice, while mixed orders use one union.
            assert_pixel(
                &image,
                30,
                40,
                if same_order {
                    [80, 160, 0, 255]
                } else {
                    [64, 128, 0, 255]
                },
            );
            assert_pixel(&image, 22, 40, BLACK);
            assert_pixel(&image, 42, 40, BLACK);
            let (width, height) = renderer.msaa_attachment_stats().0.unwrap();
            assert!(width >= 17 && height >= 17 && width <= 64 && height <= 64);
            assert_eq!(renderer.msaa_frame_stats().1, 1);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn local_native_path_gradients_keep_window_fragment_coordinates() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let background = linear_gradient(
            0.0,
            linear_color_stop(gpui::red(), 0.0),
            linear_color_stop(gpui::blue(), 1.0),
        );
        let mut path = rectangle_path(24.25, 32.5, 20.0, 24.0);
        path.color = background;
        let mut paths = Scene::default();
        paths.insert_primitive(path.clone());
        paths.finish();
        let actual = renderer.render_scene_to_image(&paths, device_size(96, 80))?;
        let mut quad = solid_quad(24.25, 32.5, 20.0, 24.0, gpui::red());
        quad.background = background;
        let mut quads = Scene::default();
        quads.insert_primitive(quad);
        quads.finish();
        let expected = renderer.render_scene_to_image(&quads, device_size(96, 80))?;
        for y in 34..55 {
            for x in 26..43 {
                assert_pixel(&actual, x, y, expected.get_pixel(x, y).0);
            }
        }
        assert_pixel(&actual, 23, 44, BLACK);
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "gpu_material_tests.rs"]
mod material_tests;
