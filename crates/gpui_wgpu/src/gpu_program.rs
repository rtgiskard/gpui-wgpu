//! Device-local procedural materials. Only uniforms and placement records cross
//! the CPU boundary. All passes precede composition in the same command buffer.
use crate::submission::SubmissionTracker;
use gpui::{
    DevicePixels, GpuDraw, GpuProgram, GpuProgramFormat, GpuProgramFrame, GpuProgramState,
    GpuSource, Size,
};
use smallvec::SmallVec;
use std::rc::Rc;
use std::sync::{Arc, Weak};
use wgpu::*;

const MAX_PROGRAMS: usize = 16;
const MAX_BYTES: u64 = 64 << 20;
const STRIDE: u64 = 48;

fn pipeline(
    device: &Device,
    shader: &ShaderModule,
    vs: &str,
    fs: &str,
    target: ColorTargetState,
    layout: Option<&PipelineLayout>,
    buffers: &[Option<VertexBufferLayout>],
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(fs),
        layout,
        vertex: VertexState {
            module: shader,
            entry_point: Some(vs),
            buffers,
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: shader,
            entry_point: Some(fs),
            targets: &[Some(target)],
            compilation_options: Default::default(),
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}
fn format(kind: GpuProgramFormat) -> TextureFormat {
    match kind {
        GpuProgramFormat::Rgba8 => TextureFormat::Rgba8Unorm,
        GpuProgramFormat::Rgba16Float => TextureFormat::Rgba16Float,
    }
}
#[derive(Clone)]
struct Pass {
    layout: BindGroupLayout,
    pipelines: Vec<RenderPipeline>,
}
struct CompiledProgram {
    passes: Vec<Pass>,
}
struct ResidentProgram {
    owner: Weak<GpuProgramState>,
    bytes: u64,
    serial: u64,
    compiled: Rc<CompiledProgram>,
    uniform: Buffer,
    targets: Option<Targets>,
}
struct Targets {
    size: [u32; 2],
    outputs: Vec<(TextureView, BindGroup)>,
    composite: BindGroup,
    rendered: Weak<GpuProgramFrame>,
}
impl CompiledProgram {
    fn compile(device: &Device, program: &GpuProgram) -> Option<Self> {
        #[cfg(not(target_family = "wasm"))]
        let scope = device.push_error_scope(ErrorFilter::Validation);
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("GPUI program"),
            source: ShaderSource::Wgsl(program.shader().into()),
        });
        let mut passes = Vec::with_capacity(program.passes().len());
        for (index, pass) in program.passes().iter().enumerate() {
            // Repeated downsampling levels share layouts and pipelines. Bind
            // groups still select their own source and destination views.
            if let Some(prior) = program.passes()[..index].iter().position(|other| {
                other.inputs.len() == pass.inputs.len()
                    && program.targets()[other.target].format
                        == program.targets()[pass.target].format
                    && other.draws.len() == pass.draws.len()
                    && other.draws.iter().zip(&pass.draws).all(|(a, b)| {
                        (a.vertex, a.fragment, a.additive) == (b.vertex, b.fragment, b.additive)
                    })
            }) {
                let existing: &Pass = &passes[prior];
                passes.push(existing.clone());
                continue;
            }
            let mut entries = vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: BufferSize::new(program.uniform_size() as u64),
                },
                count: None,
            }];
            if !pass.inputs.is_empty() {
                entries.push(BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                });
            }
            for i in 0..pass.inputs.len() {
                entries.push(BindGroupLayoutEntry {
                    binding: 1 + 2 * i as u32,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
            }
            let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipelines = pass
                .draws
                .iter()
                .map(|draw| {
                    let blend = draw.additive.then_some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent::REPLACE,
                    });
                    let target = ColorTargetState {
                        format: format(program.targets()[pass.target].format),
                        blend,
                        write_mask: ColorWrites::ALL,
                    };
                    pipeline(
                        device,
                        &shader,
                        draw.vertex,
                        draw.fragment,
                        target,
                        Some(&pipeline_layout),
                        &[],
                    )
                })
                .collect();
            passes.push(Pass { layout, pipelines });
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some(error) = gpui::block_on(scope.pop()) {
            log::error!("GPUI shader rejected: {error}");
            return None;
        }
        Some(Self { passes })
    }
}
impl ResidentProgram {
    fn new(device: &Device, program: &SelectedProgram, serial: u64) -> Self {
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("program input"),
            size: program.frame.bytes().len() as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        Self {
            compiled: program.compiled.clone(),
            owner: Arc::downgrade(program.state),
            bytes: program.frame.allocation(),
            serial,
            uniform,
            targets: None,
        }
    }
    fn allocate(
        &self,
        device: &Device,
        program: &GpuProgram,
        size: [u32; 2],
        shared: &Composite,
    ) -> Targets {
        let textures: Vec<_> = program
            .targets()
            .iter()
            .map(|spec| {
                let [width, height] = spec.extent(size);
                device.create_texture(&TextureDescriptor {
                    label: Some("program texture"),
                    size: Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: spec.levels,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: format(spec.format),
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            })
            .collect();
        let view = |target: usize, level: Option<u32>| {
            textures[target].create_view(&TextureViewDescriptor {
                base_mip_level: level.unwrap_or(0),
                mip_level_count: level.map(|_| 1),
                ..Default::default()
            })
        };
        let outputs = program
            .passes()
            .iter()
            .zip(&self.compiled.passes)
            .zip(program.output_levels())
            .map(|((pass, plan), &level)| {
                let reads: Vec<_> = pass
                    .inputs
                    .iter()
                    .map(|input| view(input.target, input.level))
                    .collect();
                let mut entries = vec![BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                }];
                if !reads.is_empty() {
                    entries.push(BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(&shared.sampler),
                    });
                }
                for (i, read) in reads.iter().enumerate() {
                    entries.push(BindGroupEntry {
                        binding: 1 + i as u32 * 2,
                        resource: BindingResource::TextureView(read),
                    });
                }
                let output = view(pass.target, Some(level));
                let group = device.create_bind_group(&BindGroupDescriptor {
                    label: None,
                    layout: &plan.layout,
                    entries: &entries,
                });
                (output, group)
            })
            .collect::<Vec<_>>();
        let composite = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &shared.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&outputs.last().unwrap().0),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&shared.sampler),
                },
            ],
        });
        Targets {
            size,
            outputs,
            composite,
            rendered: Weak::new(),
        }
    }
    fn encode(
        &mut self,
        context: &mut EncodeContext,
        program: &GpuProgram,
        frame: &Arc<GpuProgramFrame>,
        shared: &Composite,
    ) -> bool {
        if self.targets.is_none() {
            self.targets = Some(self.allocate(context.device, program, frame.size(), shared));
        }
        let targets = self.targets.as_mut().unwrap();
        if targets.rendered.as_ptr() == Arc::as_ptr(frame) {
            return false;
        }
        context.queue.write_buffer(&self.uniform, 0, frame.bytes());
        for ((pass, plan), (view, group)) in program
            .passes()
            .iter()
            .zip(&self.compiled.passes)
            .zip(&targets.outputs)
        {
            let mut render = context.encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("GPUI program pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            render.set_bind_group(0, group, &[]);
            for (draw, pipeline) in pass.draws.iter().zip(&plan.pipelines) {
                render.set_pipeline(pipeline);
                render.draw(0..draw.vertices, 0..draw.instances);
            }
        }
        true
    }
}
struct Composite {
    pipeline: RenderPipeline,
    sampler: Sampler,
    instances: Buffer,
}
impl Composite {
    fn new(device: &Device, format: TextureFormat) -> Self {
        let shader = device.create_shader_module(include_wgsl!("gpu_program.wgsl"));
        let pipeline = pipeline(
            device,
            &shader,
            "vertex",
            "fragment",
            ColorTargetState {
                format,
                blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: ColorWrites::ALL,
            },
            None,
            &[Some(VertexBufferLayout {
                array_stride: STRIDE,
                step_mode: VertexStepMode::Instance,
                attributes: &vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4],
            })],
        );
        let sampler = device.create_sampler(&SamplerDescriptor {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            ..Default::default()
        });
        let instances = device.create_buffer(&BufferDescriptor {
            label: Some("program placements"),
            size: STRIDE * super::gpu_material::MAX_DRAWS as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            sampler,
            instances,
        }
    }
}
pub(crate) struct EncodeContext<'a> {
    pub(crate) device: &'a Device,
    pub(crate) queue: &'a Queue,
    pub(crate) encoder: &'a mut CommandEncoder,
}

struct SelectedProgram<'a> {
    state: &'a Arc<GpuProgramState>,
    frame: Arc<GpuProgramFrame>,
    compiled: Rc<CompiledProgram>,
    resident: Option<usize>,
}

#[derive(Default)]
struct PreparedPrograms {
    // One slot per selected state. A blocked output leaves all its placements invisible.
    outputs: Vec<Option<(usize, Arc<GpuProgramFrame>)>>,
    placements: Vec<[f32; 12]>,
    indices: Vec<(usize, usize)>,
    resolved: collections::FxHashMap<usize, Option<usize>>,
}

struct Definition {
    owner: Weak<GpuProgram>,
    compiled: Option<Rc<CompiledProgram>>,
    used: bool,
}

#[derive(Default)]
struct ProgramCache {
    definitions: Vec<Definition>,
    residents: Vec<ResidentProgram>,
}

impl ProgramCache {
    fn compiled(
        &mut self,
        device: &Device,
        program: &Arc<GpuProgram>,
    ) -> Result<Rc<CompiledProgram>, Skip> {
        let definition = match self
            .definitions
            .iter_mut()
            .find(|d| d.owner.as_ptr() == Arc::as_ptr(program))
        {
            Some(definition) => definition,
            None => {
                self.definitions.push(Definition {
                    owner: Arc::downgrade(program),
                    compiled: CompiledProgram::compile(device, program).map(Rc::new),
                    used: true,
                });
                self.definitions.last_mut().unwrap()
            }
        };
        definition.used = true;
        definition.compiled.clone().ok_or(Skip::Shader)
    }

    // Release every displaced allocation before creating any replacements. A resize
    // preserves the state-local uniform, even if its new targets have to wait.
    fn reconcile(
        &mut self,
        selected: &mut [SelectedProgram],
        prepared: &PreparedPrograms,
        budget: &mut ProgramBudget,
        completed: u64,
    ) {
        self.definitions
            .retain_mut(|definition| std::mem::take(&mut definition.used));
        let mut index = 0;
        self.residents.retain_mut(|resident| {
            let id = resident.owner.as_ptr() as usize;
            let Some(&Some(slot)) = prepared.resolved.get(&id) else {
                budget.retire(resident.serial, resident.bytes, completed);
                return false;
            };
            let program = &mut selected[slot];
            if resident
                .targets
                .as_ref()
                .is_some_and(|t| t.size != program.frame.size())
            {
                resident.targets = None;
                let uniform = resident.uniform.size();
                budget.retire(resident.serial, resident.bytes - uniform, completed);
                resident.bytes = uniform;
            }
            program.resident = Some(index);
            index += 1;
            true
        });
    }
}

struct ProgramBudget {
    limit: u64,
    // Dropped handles can still be referenced by submitted commands. Coalesce
    // charges by serial so the list is bounded by the submission window.
    retired: Vec<(u64, u64)>,
}

impl Default for ProgramBudget {
    fn default() -> Self {
        Self {
            limit: MAX_BYTES,
            retired: Vec::new(),
        }
    }
}

impl ProgramBudget {
    fn retire(&mut self, serial: u64, bytes: u64, completed: u64) {
        if serial <= completed {
            return;
        }
        match self.retired.binary_search_by_key(&serial, |r| r.0) {
            Ok(i) => self.retired[i].1 += bytes,
            Err(i) => self.retired.insert(i, (serial, bytes)),
        }
    }

    fn retired_bytes(&self) -> u64 {
        self.retired.iter().map(|r| r.1).sum()
    }

    // Without retirements the logical selection already guarantees a fit. Otherwise
    // wait for the first completion that makes room for the whole selected set.
    fn available(
        &self,
        residents: &[ResidentProgram],
        selected: &[SelectedProgram],
        tracker: &SubmissionTracker,
    ) -> u64 {
        if self.retired.is_empty() {
            return self.limit;
        }
        let retired = self.retired_bytes();
        let requested = selected.iter().map(|p| p.frame.allocation()).sum::<u64>();
        if requested + retired <= self.limit {
            return self.limit;
        }
        let mut deficit = requested + retired - self.limit;
        for &(serial, bytes) in &self.retired {
            if bytes >= deficit {
                tracker.retry_after(serial);
                break;
            }
            deficit -= bytes;
        }
        let reused = residents.iter().map(|r| r.bytes).sum::<u64>();
        self.limit.saturating_sub(retired + reused)
    }
}

#[derive(Default)]
pub(crate) struct ProgramRenderer {
    shared: Option<Composite>,
    cache: ProgramCache,
    budget: ProgramBudget,
    prepared: PreparedPrograms,
    warnings: u8,
    #[cfg(test)]
    pub(crate) encodes: usize,
    #[cfg(test)]
    pub(crate) compilations: usize,
}

#[derive(Clone, Copy, Debug)]
enum Skip {
    Capacity,
    TextureSize,
    UniformSize,
    Budget,
    Busy,
    Shader,
}

impl ProgramRenderer {
    #[cfg(test)]
    pub(crate) fn shared_compilation(&self) -> bool {
        let residents = &self.cache.residents;
        residents.len() == 2 && Rc::ptr_eq(&residents[0].compiled, &residents[1].compiled)
    }
    #[cfg(test)]
    pub(crate) fn set_byte_limit(&mut self, limit: u64) {
        self.budget.limit = limit;
    }
    #[cfg(test)]
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.cache.residents.iter().map(|r| r.bytes).sum::<u64>() + self.budget.retired_bytes()
    }
    pub(crate) fn maintain(&mut self, completed: u64, discard: bool) {
        self.budget
            .retired
            .retain(|&(serial, _)| serial > completed);
        if discard {
            self.shared = None;
            self.cache.definitions.clear();
            self.prepared = PreparedPrograms::default();
            for resident in self.cache.residents.drain(..) {
                self.budget
                    .retire(resident.serial, resident.bytes, completed);
            }
        }
    }

    fn warn(&mut self, previous: u8, reason: Skip) {
        let bit = 1 << reason as u8;
        if (previous | self.warnings) & bit == 0 && !matches!(reason, Skip::Shader) {
            log::warn!("GPU program skipped: {reason:?}");
        }
        self.warnings |= bit;
    }

    fn select_program<'a>(
        &mut self,
        device: &Device,
        limits: &Limits,
        state: &'a Arc<GpuProgramState>,
        frame: Arc<GpuProgramFrame>,
        remaining: u64,
    ) -> Result<SelectedProgram<'a>, Skip> {
        if frame
            .size()
            .iter()
            .any(|&n| n > limits.max_texture_dimension_2d)
        {
            return Err(Skip::TextureSize);
        }
        if frame.bytes().len() as u64 > limits.max_uniform_buffer_binding_size {
            return Err(Skip::UniformSize);
        }
        if frame.allocation() > remaining {
            return Err(Skip::Budget);
        }
        Ok(SelectedProgram {
            state,
            frame,
            compiled: self.cache.compiled(device, state.program())?,
            resident: None,
        })
    }
    // Resolve each visible state once. Only valid definitions consume a logical
    // slot, and residency from a previous scene cannot change scene priority.
    fn select<'a>(
        &mut self,
        device: &Device,
        draws: &'a [GpuDraw],
        size: Size<DevicePixels>,
        previous_warnings: u8,
    ) -> SmallVec<[SelectedProgram<'a>; MAX_PROGRAMS]> {
        self.prepared.outputs.clear();
        self.prepared.indices.clear();
        self.prepared.placements.clear();
        self.prepared.resolved.clear();
        let mut selected = SmallVec::new();
        let mut remaining = self.budget.limit;
        let mut limits = None;
        #[cfg(test)]
        let cached = self.cache.definitions.len();
        for (index, draw) in draws
            .iter()
            .take(super::gpu_material::MAX_DRAWS)
            .enumerate()
        {
            let GpuSource::Program(state) = &draw.source else {
                continue;
            };
            let Some(placement) = placement(draw, size) else {
                continue;
            };
            let id = Arc::as_ptr(state) as usize;
            let slot = if let Some(slot) = self.prepared.resolved.get(&id) {
                *slot
            } else {
                let slot = state.snapshot().and_then(|frame| {
                    if selected.len() == MAX_PROGRAMS {
                        self.warn(previous_warnings, Skip::Capacity);
                        return None;
                    }
                    let limits = limits.get_or_insert_with(|| device.limits());
                    match self.select_program(device, limits, state, frame, remaining) {
                        Ok(program) => {
                            remaining -= program.frame.allocation();
                            let slot = selected.len();
                            selected.push(program);
                            Some(slot)
                        }
                        Err(reason) => {
                            self.warn(previous_warnings, reason);
                            None
                        }
                    }
                });
                self.prepared.resolved.insert(id, slot);
                slot
            };
            if let Some(slot) = slot {
                self.prepared.indices.push((index, slot));
                self.prepared.placements.push(placement);
            }
        }
        #[cfg(test)]
        {
            self.compilations += self.cache.definitions.len() - cached;
        }
        selected
    }

    pub(crate) fn prepare(
        &mut self,
        mut context: EncodeContext<'_>,
        format: TextureFormat,
        draws: &[GpuDraw],
        size: Size<DevicePixels>,
        tracker: &SubmissionTracker,
    ) {
        if draws.is_empty() && self.cache.definitions.is_empty() && self.budget.retired.is_empty() {
            self.warnings = 0;
            return;
        }
        let completed = tracker.observed();
        self.maintain(completed, false);
        let previous_warnings = std::mem::take(&mut self.warnings);
        let mut selected = self.select(context.device, draws, size, previous_warnings);
        self.cache
            .reconcile(&mut selected, &self.prepared, &mut self.budget, completed);
        if selected.is_empty() {
            self.shared = None;
            return;
        }
        let Some(serial) = tracker.next() else {
            self.warn(previous_warnings, Skip::Busy);
            self.prepared.indices.clear();
            return;
        };
        let residents = &mut self.cache.residents;
        let mut available = self.budget.available(residents, &selected, tracker);
        let mut used = false;
        for program in selected {
            let bytes = program.frame.allocation();
            let extra = bytes - program.resident.map_or(0, |i| residents[i].bytes);
            if extra > available {
                self.prepared.outputs.push(None);
                continue;
            }
            available -= extra;
            let index = program.resident.unwrap_or_else(|| {
                let index = residents.len();
                residents.push(ResidentProgram::new(context.device, &program, serial));
                index
            });
            let resident = &mut residents[index];
            resident.bytes = bytes;
            resident.serial = serial;
            let shared = self
                .shared
                .get_or_insert_with(|| Composite::new(context.device, format));
            let _encoded = resident.encode(
                &mut context,
                program.state.program(),
                &program.frame,
                shared,
            );
            #[cfg(test)]
            if _encoded {
                self.encodes += 1;
            }
            self.prepared.outputs.push(Some((index, program.frame)));
            used = true;
        }
        if used {
            tracker.mark_used();
            let shared = self.shared.as_ref().expect("prepared composite");
            context.queue.write_buffer(
                &shared.instances,
                0,
                bytemuck::cast_slice(&self.prepared.placements),
            );
        }
    }
    pub(crate) fn draw(&self, index: usize, pass: &mut RenderPass) {
        let Ok(instance) = self.prepared.indices.binary_search_by_key(&index, |p| p.0) else {
            return;
        };
        let slot = self.prepared.indices[instance].1;
        let Some((index, _)) = &self.prepared.outputs[slot] else {
            return;
        };
        let shared = self.shared.as_ref().expect("prepared composite");
        let targets = self.cache.residents[*index]
            .targets
            .as_ref()
            .expect("prepared output");
        pass.set_pipeline(&shared.pipeline);
        pass.set_vertex_buffer(0, shared.instances.slice(..));
        pass.set_bind_group(0, &targets.composite, &[]);
        pass.draw(0..4, instance as u32..instance as u32 + 1);
    }
    pub(crate) fn submitted(&mut self) {
        for (index, frame) in self.prepared.outputs.drain(..).flatten() {
            self.cache.residents[index]
                .targets
                .as_mut()
                .expect("submitted output")
                .rendered = Arc::downgrade(&frame);
        }
    }
}

fn placement(draw: &GpuDraw, size: Size<DevicePixels>) -> Option<[f32; 12]> {
    if !super::gpu_material::valid_placement(draw) || draw.opacity <= 0. {
        return None;
    }
    let viewport = size.map(|n| n.0 as f32);
    let clip = draw.visible_bounds();
    let left = clip.left().0.max(0.);
    let top = clip.top().0.max(0.);
    let right = clip.right().0.min(viewport.width);
    let bottom = clip.bottom().0.min(viewport.height);
    (right > left && bottom > top).then_some([
        draw.bounds.origin.x.0,
        draw.bounds.origin.y.0,
        draw.bounds.size.width.0,
        draw.bounds.size.height.0,
        left,
        top,
        right,
        bottom,
        viewport.width,
        viewport.height,
        draw.opacity,
        0.,
    ])
}
