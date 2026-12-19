use anyhow::{Context as _, Result};
use etagere::{BucketedAtlasAllocator, size2};
use gpui::{
    AtlasBackend, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTextureList,
    AtlasTile, Bounds, DevicePixels, ImageBlurEdge, PlatformAtlas, Point, RenderBlurredImageParams,
    Size,
};
use parking_lot::Mutex;
use std::{borrow::Cow, ops, sync::Arc};

use crate::{WgpuContext, image_preblur::ImagePreblur};

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    size2(size.width.0, size.height.0)
}

fn etagere_point_to_device(point: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels(point.x),
        y: DevicePixels(point.y),
    }
}

pub struct WgpuAtlas(Mutex<AtlasState<WgpuAtlasTextures>>);

struct WgpuAtlasTextures {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    max_texture_size: u32,
    color_texture_format: wgpu::TextureFormat,
    storage: WgpuAtlasStorage,
    next_texture_generation: u64,
    uploads_pending: bool,
    // Separable preblur keeps its intermediate in `Rgba16Float`.
    half_float_render_targets: bool,
    // Created on first use for this device.
    preblur: Option<ImagePreblur>,
}

pub struct WgpuTextureInfo {
    pub view: wgpu::TextureView,
    /// Distinguishes new textures that reuse an [`AtlasTextureId`].
    pub generation: u64,
}

impl WgpuAtlas {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        color_texture_format: wgpu::TextureFormat,
        half_float_render_targets: bool,
    ) -> Self {
        let max_texture_size = device.limits().max_texture_dimension_2d;
        WgpuAtlas(Mutex::new(AtlasState::new(WgpuAtlasTextures {
            device,
            queue,
            max_texture_size,
            color_texture_format,
            storage: WgpuAtlasStorage::default(),
            next_texture_generation: 0,
            uploads_pending: false,
            half_float_render_targets,
            preblur: None,
        })))
    }

    pub fn from_context(context: &WgpuContext) -> Self {
        Self::new(
            context.device.clone(),
            context.queue.clone(),
            context.color_texture_format(),
            context.supports_half_float_render_targets(),
        )
    }

    /// Selects the separable or the single-pass preblur, as half-float render
    /// target support would.
    #[cfg(test)]
    pub(crate) fn set_separable_preblur(&self, separable: bool) {
        let mut state = self.0.lock();
        state.backend.half_float_render_targets = separable;
        state.backend.preblur = None;
    }

    /// Reset before submitting to this atlas's queue, never afterwards: a
    /// concurrent insert must keep its flag even if it races with submission.
    pub(crate) fn before_submit(&self) {
        self.0.lock().backend.uploads_pending = false;
    }

    /// A skipped frame still has to advance staged uploads. Submit outside the
    /// atlas lock; WGPU retains their textures until the submission completes.
    pub(crate) fn submit_pending_uploads(&self) {
        let queue = {
            let mut state = self.0.lock();
            if !std::mem::take(&mut state.backend.uploads_pending) {
                return;
            }
            state.backend.queue.clone()
        };
        queue.submit([]);
    }

    /// Returns the view backing `id`, or `None` after its last tile is retired.
    /// Removed image keys keep their tiles until the replayable scene releases
    /// them. Recovery may invalidate all pages independently of scene contents.
    pub fn get_texture_info(&self, id: AtlasTextureId) -> Option<WgpuTextureInfo> {
        let lock = self.0.lock();
        let texture = lock.backend.storage.get(id)?;
        Some(WgpuTextureInfo {
            view: texture.view.clone(),
            generation: texture.generation,
        })
    }

    /// Clears all cached textures and tiles, forcing them to be recreated.
    /// Use this for incremental recovery when the device is still valid.
    pub fn clear(&self) {
        self.0.lock().clear(|textures| {
            textures.storage = WgpuAtlasStorage::default();
        });
    }

    /// Handles device lost by clearing all textures and cached tiles.
    /// The atlas will lazily recreate textures as needed on subsequent frames.
    pub fn handle_device_lost(&self, context: &WgpuContext) {
        self.0.lock().clear(|textures| {
            textures.device = context.device.clone();
            textures.queue = context.queue.clone();
            textures.max_texture_size = context.device.limits().max_texture_dimension_2d;
            textures.color_texture_format = context.color_texture_format();
            textures.half_float_render_targets = context.supports_half_float_render_targets();
            textures.storage = WgpuAtlasStorage::default();
            textures.uploads_pending = false;
            textures.preblur = None;
        });
    }
}

impl PlatformAtlas for WgpuAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.0.lock().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.0.lock().remove(key);
    }

    fn get_or_insert_blurred_image<'a>(
        &self,
        params: RenderBlurredImageParams,
        keep_source: bool,
        build_source: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        let mut state = self.0.lock();
        state
            .get_or_insert_tile(params.clone().into(), |state| {
                let source_key = params.source.clone().into();
                let source_was_cached = state.contains(&source_key);
                let source = state
                    .get_or_insert_with(source_key, build_source)?
                    .context("blurred image has no source frame")?;
                // A released source keeps no tile: the blur overwrites it in place.
                // The allocator frees only whole buckets, so a separate target
                // would leave the source's space pinned beside it.
                if !keep_source && !source_was_cached {
                    state.detach_source_frame(&params.source);
                    state
                        .backend
                        .preblur(source, source, params.radius_texels(), params.edge);
                    return Ok(source);
                }
                let backend = &mut state.backend;
                let target = backend
                    .allocate(source.bounds.size, AtlasTextureKind::Polychrome)
                    .context("failed to allocate")?;
                backend.preblur(source, target, params.radius_texels(), params.edge);
                Ok(target)
            })
            .map(Some)
    }

    fn finish_frame(&self, scene: &gpui::Scene) {
        // Each renderer owns its atlas. Dropped pages remain alive in submitted
        // wgpu commands; later uploads and submissions are ordered on the queue.
        self.0.lock().finish_frame(scene);
    }

    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    fn contains(&self, key: &AtlasKey) -> bool {
        self.0.lock().contains(key)
    }
}

impl AtlasBackend for WgpuAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        size: Size<DevicePixels>,
        bytes: Cow<'_, [u8]>,
    ) -> Result<AtlasTile> {
        let tile = self.allocate(size, kind).context("failed to allocate")?;
        self.upload_texture(tile.texture_id, tile.bounds, bytes);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let Some(texture_slot) = self.storage[id.kind].textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                self.storage[id.kind]
                    .free_list
                    .push(texture.id.index as usize);
            } else {
                *texture_slot = Some(texture);
            }
        }
    }
}

impl WgpuAtlasTextures {
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
    ) -> Option<AtlasTile> {
        if size.width.0 <= 0
            || size.height.0 <= 0
            || size.width.0 as u32 > self.max_texture_size
            || size.height.0 as u32 > self.max_texture_size
        {
            return None;
        }

        {
            let textures = &mut self.storage[texture_kind];

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        self.allocate_texture(size, texture_kind)
    }

    fn allocate_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
    ) -> Option<AtlasTile> {
        const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
            width: DevicePixels(1024),
            height: DevicePixels(1024),
        };
        let max_texture_size = self.max_texture_size as i32;
        let max_atlas_size = Size {
            width: DevicePixels(max_texture_size),
            height: DevicePixels(max_texture_size),
        };

        let size = min_size.max(&DEFAULT_ATLAS_SIZE).min(&max_atlas_size);
        // Bucket alignment can reject even a device-valid size. Reserve the first
        // tile before creating a GPU texture or consuming a reusable storage slot.
        let mut allocator = BucketedAtlasAllocator::new(device_size_to_etagere(size));
        let allocation = allocator.allocate(device_size_to_etagere(min_size))?;
        let format = match kind {
            AtlasTextureKind::Monochrome => wgpu::TextureFormat::R8Unorm,
            AtlasTextureKind::Subpixel | AtlasTextureKind::Polychrome => self.color_texture_format,
        };

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let texture_list = &mut self.storage[kind];
        let index = texture_list.free_list.pop();
        let generation = self.next_texture_generation;
        self.next_texture_generation = self.next_texture_generation.wrapping_add(1);

        let mut atlas_texture = WgpuAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            generation,
            allocator,
            format,
            texture,
            view,
            live_atlas_keys: 0,
        };
        let tile = atlas_texture.tile_for_allocation(min_size, allocation);

        if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
        } else {
            texture_list.textures.push(Some(atlas_texture));
        }
        Some(tile)
    }

    fn upload_texture(
        &mut self,
        id: AtlasTextureId,
        bounds: Bounds<DevicePixels>,
        bytes: Cow<'_, [u8]>,
    ) {
        let texture = self
            .storage
            .get(id)
            .expect("allocated atlas texture exists");
        let data = swizzle_upload_data(bytes, texture.format);
        // WGPU copies into its staging storage now and executes on the next
        // submission. Keep borrowed pixels borrowed unless channel conversion
        // requires a mutable buffer; there is no second CPU upload queue.
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: bounds.origin.x.0 as u32,
                    y: bounds.origin.y.0 as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bounds.size.width.0 as u32 * texture.bytes_per_pixel() as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: bounds.size.width.0 as u32,
                height: bounds.size.height.0 as u32,
                depth_or_array_layers: 1,
            },
        );
        self.uploads_pending = true;
    }

    fn preblur(
        &mut self,
        source: AtlasTile,
        target: AtlasTile,
        radius_texels: f32,
        edge: ImageBlurEdge,
    ) {
        let preblur = self.preblur.get_or_insert_with(|| {
            ImagePreblur::new(
                &self.device,
                self.color_texture_format,
                self.half_float_render_targets,
            )
        });
        let source_view = &self
            .storage
            .get(source.texture_id)
            .expect("cached source texture exists")
            .view;
        let target_texture = &self
            .storage
            .get(target.texture_id)
            .expect("allocated atlas texture exists")
            .texture;
        preblur.blur(
            &self.device,
            &self.queue,
            source_view,
            target_texture,
            source,
            target,
            radius_texels,
            edge,
        );
    }
}

#[derive(Default)]
struct WgpuAtlasStorage {
    monochrome_textures: AtlasTextureList<WgpuAtlasTexture>,
    subpixel_textures: AtlasTextureList<WgpuAtlasTexture>,
    polychrome_textures: AtlasTextureList<WgpuAtlasTexture>,
}

impl ops::Index<AtlasTextureKind> for WgpuAtlasStorage {
    type Output = AtlasTextureList<WgpuAtlasTexture>;
    fn index(&self, kind: AtlasTextureKind) -> &Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
        }
    }
}

impl ops::IndexMut<AtlasTextureKind> for WgpuAtlasStorage {
    fn index_mut(&mut self, kind: AtlasTextureKind) -> &mut Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
        }
    }
}

impl WgpuAtlasStorage {
    fn get(&self, id: AtlasTextureId) -> Option<&WgpuAtlasTexture> {
        self[id.kind]
            .textures
            .get(id.index as usize)
            .and_then(|t| t.as_ref())
    }
}

struct WgpuAtlasTexture {
    id: AtlasTextureId,
    generation: u64,
    allocator: BucketedAtlasAllocator,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    live_atlas_keys: u32,
}

impl WgpuAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        Some(self.tile_for_allocation(size, allocation))
    }

    fn tile_for_allocation(
        &mut self,
        size: Size<DevicePixels>,
        allocation: etagere::Allocation,
    ) -> AtlasTile {
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            padding: 0,
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
        };
        self.live_atlas_keys += 1;
        tile
    }

    fn bytes_per_pixel(&self) -> u8 {
        match self.format {
            wgpu::TextureFormat::R8Unorm => 1,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm => 4,
            _ => 4,
        }
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&self) -> bool {
        self.live_atlas_keys == 0
    }
}

fn swizzle_upload_data(mut bytes: Cow<'_, [u8]>, format: wgpu::TextureFormat) -> Cow<'_, [u8]> {
    if format == wgpu::TextureFormat::Rgba8Unorm {
        for pixel in bytes.to_mut().as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
    }
    bytes
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use gpui::block_on;
    use gpui::{ImageId, RenderImageParams};
    use std::sync::Arc;

    fn test_device_and_queue() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                backend_options: wgpu::BackendOptions::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request adapter: {error}"))?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("wgpu_atlas_test_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits())
                        .using_alignment(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    default_queue: wgpu::QueueDescriptor::default(),
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request device: {error}"))?;
            Ok((Arc::new(device), Arc::new(queue)))
        })
    }

    #[test]
    fn rejected_insertions_preserve_pages_tiles_and_reusable_slots() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm, true);
        let mut state = atlas.0.lock();
        let backend = &mut state.backend;
        // Keep the regression bounded and exercise shelf rounding at an odd limit.
        backend.max_texture_size = 65;
        let kind = AtlasTextureKind::Monochrome;
        let size = Size {
            width: DevicePixels(65),
            height: DevicePixels(65),
        };
        let mut keeper: Option<AtlasTile> = None;
        for phase in 0..3 {
            let generation = backend.next_texture_generation;
            let page_count = backend.storage[kind].textures.len();
            let free_list = backend.storage[kind].free_list.clone();
            for _ in 0..8 {
                for (width, height) in [(0, 1), (1, 0), (-1, 1), (1, -1), (66, 1), (1, 66)] {
                    let invalid_size = Size {
                        width: DevicePixels(width),
                        height: DevicePixels(height),
                    };
                    assert!(
                        backend
                            .insert(kind, invalid_size, Cow::Borrowed(&[]))
                            .is_err()
                    );
                    assert_eq!(backend.storage[kind].textures.len(), page_count);
                    assert_eq!(backend.storage[kind].free_list, free_list);
                    assert_eq!(backend.next_texture_generation, generation);
                    if let Some(tile) = keeper {
                        let texture = backend.storage.get(tile.texture_id).unwrap();
                        assert_eq!(texture.live_atlas_keys, 1);
                        assert_eq!(texture.generation, generation - 1);
                    }
                }
            }
            match phase {
                0 => {
                    let tile = backend.insert(kind, size, Cow::Borrowed(&[7; 65 * 65]))?;
                    assert_eq!(tile.bounds.size, size);
                    keeper = Some(tile);
                }
                1 => {
                    let tile = keeper.take().unwrap();
                    backend.remove(tile);
                    assert!(backend.storage.get(tile.texture_id).is_none());
                    assert_eq!(
                        backend.storage[kind].free_list,
                        [tile.texture_id.index as usize]
                    );
                }
                _ => {
                    let tile = backend.insert(kind, size, Cow::Borrowed(&[9; 65 * 65]))?;
                    assert_eq!(tile.texture_id.index, free_list[0] as u32);
                    assert_eq!(backend.storage[kind].textures.len(), page_count);
                    assert_eq!(
                        backend.storage.get(tile.texture_id).unwrap().generation,
                        generation
                    );
                    assert!(backend.storage[kind].free_list.is_empty());
                    backend.remove(tile);
                    assert!(backend.storage.get(tile.texture_id).is_none());
                    assert_eq!(backend.storage[kind].free_list.len(), 1);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn remove_deallocates_tile_space_for_reuse() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm, true);

        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let big = Size {
            width: DevicePixels(700),
            height: DevicePixels(700),
        };

        let make_key = |image_id: usize| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey, size: Size<DevicePixels>| {
            let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let keeper_key = make_key(1);
        let big_key_a = make_key(2);
        let big_key_b = make_key(3);

        let keeper_tile = insert(keeper_key, small);
        let tile_a = insert(big_key_a.clone(), big);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);

        atlas.remove(&big_key_a);
        atlas.finish_frame(&gpui::Scene::default());
        let tile_b = insert(big_key_b, big);
        assert_eq!(tile_b.texture_id, keeper_tile.texture_id);
        Ok(())
    }

    #[test]
    fn reused_texture_id_has_new_generation() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm, true);
        let size = Size {
            width: DevicePixels(700),
            height: DevicePixels(700),
        };
        let make_key = |image_id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey| {
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((
                        size,
                        Cow::Owned(vec![0; size.width.0 as usize * size.height.0 as usize * 4]),
                    )))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let first_key = make_key(1);
        let first_tile = insert(first_key.clone());
        let first_generation = atlas
            .get_texture_info(first_tile.texture_id)
            .context("first texture should exist")?
            .generation;
        atlas.remove(&first_key);
        atlas.finish_frame(&gpui::Scene::default());
        assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

        let second_tile = insert(make_key(2));
        let second_generation = atlas
            .get_texture_info(second_tile.texture_id)
            .context("second texture should exist")?
            .generation;

        assert_eq!(second_tile.texture_id, first_tile.texture_id);
        assert_ne!(second_generation, first_generation);
        Ok(())
    }

    #[test]
    fn removed_image_pixels_survive_replay_until_scene_retirement() -> anyhow::Result<()> {
        use gpui::{
            ContentMask, Corners, PlatformHeadlessRenderer, PolychromeSprite, ScaledPixels, Scene,
            TransformationMatrix,
        };

        let mut renderer = crate::WgpuHeadlessRenderer::new()?;
        let atlas = renderer.sprite_atlas();
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let insert = |id, pixel: [u8; 4]| {
            atlas
                .get_or_insert_with(key(id), &mut || {
                    Ok(Some((
                        Size::new(DevicePixels(1024), DevicePixels(1024)),
                        Cow::Owned(pixel.repeat(1024 * 1024)),
                    )))
                })
                .unwrap()
                .unwrap()
        };
        let old_tile = insert(91, [0, 0, 255, 255]);
        // Window image cropping changes tile bounds, not allocation identity.
        let mut cropped_tile = old_tile;
        cropped_tile.bounds.origin = Point::new(DevicePixels(32), DevicePixels(32));
        cropped_tile.bounds.size = Size::new(DevicePixels(64), DevicePixels(64));
        let bounds = Bounds::new(
            Point::default(),
            Size::new(ScaledPixels(8.), ScaledPixels(8.)),
        );
        let sprite = PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
            tile: cropped_tile,
            transformation: TransformationMatrix::default(),
            source_tile_bounds: old_tile.bounds,
            effects: gpui::ImageEffects::default(),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(sprite);
        scene.finish();
        let size = Size::new(DevicePixels(8), DevicePixels(8));
        assert_eq!(
            renderer
                .render_scene_to_image(&scene, size)?
                .get_pixel(4, 4)
                .0,
            [255, 0, 0, 255]
        );

        atlas.remove(&key(91));
        assert!(!atlas.contains(&key(91)));
        // Recreating the same key must not overwrite the old allocation, even
        // before the first retirement hook has observed its scene.
        let replacement = insert(91, [0, 255, 0, 255]);
        assert_ne!(replacement.texture_id, old_tile.texture_id);
        atlas.finish_frame(&scene);
        assert_eq!(
            renderer
                .render_scene_to_image(&scene, size)?
                .get_pixel(4, 4)
                .0,
            [255, 0, 0, 255]
        );

        let mut replay = Scene::default();
        replay.replay(0..1, &scene);
        replay.finish();
        scene.clear();
        atlas.finish_frame(&replay);
        assert_eq!(
            renderer
                .render_scene_to_image(&replay, size)?
                .get_pixel(4, 4)
                .0,
            [255, 0, 0, 255]
        );
        replay.clear();
        atlas.finish_frame(&replay);
        let reused = insert(92, [255, 0, 0, 255]);
        assert_eq!(reused.texture_id, old_tile.texture_id);
        let mut current = Scene::default();
        current.insert_primitive(PolychromeSprite {
            tile: replacement,
            source_tile_bounds: replacement.bounds,
            ..sprite
        });
        current.finish();
        assert_eq!(
            renderer
                .render_scene_to_image(&current, size)?
                .get_pixel(4, 4)
                .0,
            [0, 255, 0, 255]
        );
        Ok(())
    }

    #[test]
    fn glyph_reclamation_preserves_replayed_pixels_and_unreferenced_images() -> anyhow::Result<()> {
        use gpui::{
            ContentMask, Corners, FontId, GlyphId, MonochromeSprite, PlatformHeadlessRenderer,
            PolychromeSprite, RenderGlyphParams, ScaledPixels, Scene, SubpixelSprite,
            TransformationMatrix, px,
        };

        fn glyph(id: u32, kind: AtlasTextureKind) -> AtlasKey {
            RenderGlyphParams {
                font_id: FontId(0),
                glyph_id: GlyphId(id),
                font_size: px(16.),
                subpixel_variant: Point::default(),
                scale_factor: 1.,
                is_emoji: kind == AtlasTextureKind::Polychrome,
                subpixel_rendering: kind == AtlasTextureKind::Subpixel,
                dilation: 0,
            }
            .into()
        }

        fn insert(atlas: &dyn PlatformAtlas, key: AtlasKey, edge: i32, pixel: &[u8]) -> AtlasTile {
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((
                        Size::new(DevicePixels(edge), DevicePixels(edge)),
                        Cow::Owned(pixel.repeat((edge * edge) as usize)),
                    )))
                })
                .expect("test atlas allocation succeeds")
                .expect("builder supplies pixels")
        }

        let bounds = |x: f32| Bounds {
            origin: Point {
                x: ScaledPixels(x),
                y: ScaledPixels(0.),
            },
            size: Size::new(ScaledPixels(32.), ScaledPixels(32.)),
        };
        let mono = |tile, x, color| MonochromeSprite {
            order: 0,
            pad: 0,
            bounds: bounds(x),
            content_mask: ContentMask { bounds: bounds(x) },
            color,
            tile,
            transformation: TransformationMatrix::default(),
        };
        let color = |tile: gpui::AtlasTile, x| PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.,
            bounds: bounds(x),
            content_mask: ContentMask { bounds: bounds(x) },
            corner_radii: Corners::default(),
            tile,
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            transformation: TransformationMatrix::default(),
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            source_tile_bounds: tile.bounds,
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            effects: gpui::ImageEffects::default(),
        };
        let assert_pixel = |image: &image::RgbaImage, x, expected: [u8; 4]| {
            let actual = image.get_pixel(x, 16).0;
            assert!(
                actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 3),
                "pixel {x}: {actual:?}, expected {expected:?}"
            );
        };

        let mut renderer = crate::WgpuHeadlessRenderer::new()?;
        let atlas = renderer.sprite_atlas();
        // Historical text occupies pages that the small cached scene no longer
        // uses. Full-page tiles make placement deterministic across allocators.
        for id in 0..8193 {
            insert(
                atlas.as_ref(),
                glyph(id, AtlasTextureKind::Monochrome),
                1,
                &[255],
            );
        }
        let mono_key = glyph(20_000, AtlasTextureKind::Monochrome);
        let mono_tile = insert(atlas.as_ref(), mono_key.clone(), 1024, &[255]);
        let image_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(81),
            frame_index: 0,
        });
        let image_tile = insert(atlas.as_ref(), image_key.clone(), 1024, &[0, 0, 255, 255]);
        let discarded_color_key = glyph(20_001, AtlasTextureKind::Polychrome);
        insert(
            atlas.as_ref(),
            discarded_color_key.clone(),
            1024,
            &[0, 255, 0, 255],
        );
        let color_key = glyph(20_002, AtlasTextureKind::Polychrome);
        let color_tile = insert(atlas.as_ref(), color_key.clone(), 1, &[255, 0, 0, 255]);
        let neighbor_key = glyph(20_003, AtlasTextureKind::Polychrome);
        let neighbor = insert(atlas.as_ref(), neighbor_key.clone(), 1, &[0, 255, 0, 255]);
        assert_eq!(neighbor.texture_id, color_tile.texture_id);
        let subpixel_key = glyph(20_004, AtlasTextureKind::Subpixel);
        let subpixel_tile = insert(
            atlas.as_ref(),
            subpixel_key.clone(),
            16,
            &[255, 255, 255, 255],
        );

        let mut scene = Scene::default();
        scene.insert_primitive(mono(mono_tile, 0., gpui::white()));
        scene.insert_primitive(SubpixelSprite {
            order: 0,
            pad: 0,
            bounds: bounds(32.),
            content_mask: ContentMask {
                bounds: bounds(32.),
            },
            color: gpui::white(),
            tile: subpixel_tile,
            transformation: TransformationMatrix::default(),
        });
        scene.insert_primitive(color(color_tile, 64.));
        scene.finish();
        let size = Size::new(DevicePixels(96), DevicePixels(32));
        let baseline = renderer.render_scene_to_image(&scene, size)?;
        assert_pixel(&baseline, 16, [255, 255, 255, 255]);
        assert_pixel(&baseline, 48, [255, 255, 255, 255]);
        assert_pixel(&baseline, 80, [0, 0, 255, 255]);

        let mut spare = Scene::default();
        for _ in 0..119 {
            spare.replay(0..scene.len(), &scene);
            spare.finish();
            std::mem::swap(&mut scene, &mut spare);
            spare.clear();
            atlas.finish_frame(&scene);
        }
        assert!(atlas.contains(&glyph(0, AtlasTextureKind::Monochrome)));
        atlas.finish_frame(&scene);
        assert!(!atlas.contains(&glyph(0, AtlasTextureKind::Monochrome)));
        assert!(!atlas.contains(&glyph(8192, AtlasTextureKind::Monochrome)));
        assert!(!atlas.contains(&discarded_color_key));
        assert!(atlas.contains(&mono_key));
        assert!(atlas.contains(&subpixel_key));
        assert!(atlas.contains(&color_key));
        assert!(atlas.contains(&neighbor_key));
        assert!(atlas.contains(&image_key));

        // Reuse a reclaimed page and paint both cached glyphs and a new glyph.
        // A formerly unreferenced image must also still have its original pixels.
        let new_tile = insert(
            atlas.as_ref(),
            glyph(30_000, AtlasTextureKind::Monochrome),
            16,
            &[255],
        );
        let mut next = Scene::default();
        next.replay(0..scene.len(), &scene);
        next.insert_primitive(mono(new_tile, 96., gpui::red()));
        next.insert_primitive(color(image_tile, 128.));
        next.finish();
        let image = renderer
            .render_scene_to_image(&next, Size::new(DevicePixels(160), DevicePixels(32)))?;
        assert_pixel(&image, 16, [255, 255, 255, 255]);
        assert_pixel(&image, 48, [255, 255, 255, 255]);
        assert_pixel(&image, 80, [0, 0, 255, 255]);
        assert_pixel(&image, 112, [255, 0, 0, 255]);
        assert_pixel(&image, 144, [255, 0, 0, 255]);
        // The old cached scene remains presentable even after page reuse.
        let replayed = renderer.render_scene_to_image(&scene, size)?;
        assert_eq!(replayed.as_raw(), baseline.as_raw());
        Ok(())
    }

    #[test]
    fn swizzle_upload_data_preserves_bgra_uploads() {
        let input = vec![0x10, 0x20, 0x30, 0x40];
        assert_eq!(
            swizzle_upload_data(Cow::Borrowed(&input), wgpu::TextureFormat::Bgra8Unorm),
            input
        );
    }

    #[test]
    fn swizzle_upload_data_converts_bgra_to_rgba() {
        let input = vec![0x10, 0x20, 0x30, 0x40, 0xAA, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            swizzle_upload_data(Cow::Owned(input), wgpu::TextureFormat::Rgba8Unorm),
            vec![0x30, 0x20, 0x10, 0x40, 0xCC, 0xBB, 0xAA, 0xDD]
        );
    }
}
