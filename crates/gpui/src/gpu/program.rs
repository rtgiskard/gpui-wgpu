//! Trusted WGSL programs. The backend owns all textures and pipelines.
use anyhow::{Result, ensure};
use parking_lot::RwLock;
use std::sync::Arc;

/// Format of a program-local, filterable render target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProgramFormat {
    /// Linear, normalized eight-bit channels.
    Rgba8,
    /// Half-float channels for HDR intermediates.
    Rgba16Float,
}

/// One texture, sized relative to the published physical extent.
#[derive(Clone, Copy, Debug)]
pub struct GpuProgramTarget {
    /// Base resolution is the extent divided by this value, rounded down, at least one pixel.
    pub divisor: u32,
    /// Each level must be rendered explicitly, in ascending order.
    pub levels: u32,
    /// Color storage.
    pub format: GpuProgramFormat,
}

impl GpuProgramTarget {
    /// Physical base level for a validated program target.
    pub fn extent(&self, size: [u32; 2]) -> [u32; 2] {
        size.map(|v| (v / self.divisor).max(1))
    }
}

/// Texture sampled by a pass. The destination mip must be disjoint from all reads.
#[derive(Clone, Copy, Debug)]
pub struct GpuProgramInput {
    /// Index in the program's target list.
    pub target: usize,
    /// One previously written level, or the entire completed chain.
    pub level: Option<u32>,
}

/// A triangle strip with procedural vertices and no vertex buffers.
#[derive(Clone, Copy, Debug)]
pub struct GpuProgramDraw {
    /// WGSL vertex entry point.
    pub vertex: &'static str,
    /// WGSL fragment entry point.
    pub fragment: &'static str,
    /// Strip length per instance.
    pub vertices: u32,
    /// Number of strips.
    pub instances: u32,
    /// Add RGB contributions instead of replacing the pixel. Alpha is replaced.
    pub additive: bool,
}

/// Renders the next mip of `target`, starting with a transparent clear.
#[derive(Clone, Debug)]
pub struct GpuProgramPass {
    /// Index of the texture written by this pass.
    pub target: usize,
    /// Up to two textures at group 0 bindings 1 and 3, with a linear sampler at 2.
    pub inputs: Vec<GpuProgramInput>,
    /// Draws execute in declaration order.
    pub draws: Vec<GpuProgramDraw>,
}

/// One coherent uniform publication. The output size is independent of placement.
#[derive(Debug)]
pub struct GpuProgramFrame {
    size: [u32; 2],
    bytes: Box<[u8]>,
    allocation: u64,
}
impl GpuProgramFrame {
    /// Physical resolution of the full-size target.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    /// Raw WGSL uniform buffer, including the application's alignment padding.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Texture and uniform payload bytes for backend budget admission.
    pub fn allocation(&self) -> u64 {
        self.allocation
    }
}

/// A trusted application shader shared across independent instances. The last target
/// is the full-size, straight-alpha output sampled in scene order. All draws use
/// group 0 binding 0 for a uniform buffer of fixed size.
#[derive(Debug)]
pub struct GpuProgram {
    shader: &'static str,
    targets: Vec<GpuProgramTarget>,
    passes: Vec<GpuProgramPass>,
    output_levels: [u32; 16],
    uniform_size: usize,
}
impl GpuProgram {
    /// Check resource dependencies and bound work before any device allocation.
    /// The WGPU backend checks entry points and shader bindings on first use.
    pub fn new(
        shader: &'static str,
        uniform_size: usize,
        targets: Vec<GpuProgramTarget>,
        passes: Vec<GpuProgramPass>,
    ) -> Result<Arc<Self>> {
        ensure!(
            !cfg!(target_family = "wasm"),
            "GPU programs require native WGPU"
        );
        ensure!(
            (1..=8).contains(&targets.len()) && (1..=16).contains(&passes.len()),
            "invalid program size"
        );
        ensure!(
            !shader.is_empty() && shader.len() <= 256 * 1024,
            "invalid WGSL size"
        );
        ensure!(
            (16..=65536).contains(&uniform_size) && uniform_size.is_multiple_of(16),
            "invalid uniform size"
        );
        ensure!(
            targets
                .iter()
                .all(|t| t.divisor > 0 && (1..=13).contains(&t.levels)),
            "invalid target dimensions"
        );
        let output = targets.last().unwrap();
        ensure!(
            output.divisor == 1
                && output.levels == 1
                && passes.last().unwrap().target == targets.len() - 1,
            "expected full-size final output"
        );
        let mut written = [0u32; 8];
        let mut vertices = 0u64;
        let mut output_levels = [0; 16];
        for (pass, level) in passes.iter().zip(&mut output_levels) {
            ensure!(
                pass.target < targets.len() && written[pass.target] < targets[pass.target].levels,
                "invalid render target"
            );
            ensure!(
                pass.inputs.len() <= 2 && (1..=8).contains(&pass.draws.len()),
                "invalid pass size"
            );
            for input in &pass.inputs {
                let target = targets
                    .get(input.target)
                    .ok_or_else(|| anyhow::anyhow!("missing program texture"))?;
                ensure!(
                    match input.level {
                        Some(level) => level < written[input.target],
                        None => written[input.target] == target.levels,
                    },
                    "texture read before write"
                );
            }
            *level = written[pass.target];
            written[pass.target] += 1;
            for draw in &pass.draws {
                vertices =
                    vertices.saturating_add(u64::from(draw.vertices) * u64::from(draw.instances));
                ensure!(
                    draw.vertices >= 3 && draw.instances > 0 && vertices <= 4_194_304,
                    "invalid program draw count"
                );
            }
        }
        ensure!(
            targets.iter().zip(written).all(|(t, n)| t.levels == n),
            "incomplete program targets"
        );
        Ok(Arc::new(Self {
            shader,
            targets,
            passes,
            output_levels,
            uniform_size,
        }))
    }
    /// Size of the per-instance uniform buffer in bytes.
    pub fn uniform_size(&self) -> usize {
        self.uniform_size
    }
    fn allocation(&self, size: [u32; 2]) -> Result<u64> {
        let mut allocation = self.uniform_size as u64;
        for target in &self.targets {
            let [mut w, mut h] = target.extent(size);
            ensure!(target.levels <= w.max(h).ilog2() + 1, "too many mip levels");
            let stride = match target.format {
                GpuProgramFormat::Rgba8 => 4,
                GpuProgramFormat::Rgba16Float => 8,
            };
            for _ in 0..target.levels {
                allocation += u64::from(w) * u64::from(h) * stride;
                w = (w / 2).max(1);
                h = (h / 2).max(1);
            }
        }
        Ok(allocation)
    }

    /// Module shared by all passes.
    pub fn shader(&self) -> &'static str {
        self.shader
    }
    /// Textures in declaration order.
    pub fn targets(&self) -> &[GpuProgramTarget] {
        &self.targets
    }
    /// Destination mip for each pass, in execution order.
    pub fn output_levels(&self) -> &[u32] {
        &self.output_levels[..self.passes.len()]
    }
    /// Validated pass schedule.
    pub fn passes(&self) -> &[GpuProgramPass] {
        &self.passes
    }
}

/// Independent input and rendered output. Share a state across placements to
/// reuse the same pixels. Publishing does not schedule a repaint.
#[derive(Debug)]
pub struct GpuProgramState {
    program: Arc<GpuProgram>,
    current: RwLock<Option<Arc<GpuProgramFrame>>>,
}
impl GpuProgramState {
    /// Create an empty instance of the given program.
    pub fn new(program: Arc<GpuProgram>) -> Arc<Self> {
        Arc::new(Self {
            program,
            current: RwLock::default(),
        })
    }
    /// Definition used by this instance throughout its lifetime.
    pub fn program(&self) -> &Arc<GpuProgram> {
        &self.program
    }
    /// Publish a complete input. Invalid updates leave the previous input intact.
    pub fn publish(&self, size: [u32; 2], bytes: Box<[u8]>) -> Result<()> {
        ensure!(
            bytes.len() == self.program.uniform_size && size.iter().all(|v| (1..=8192).contains(v)),
            "invalid program frame"
        );
        let allocation = self.program.allocation(size)?;
        let frame = Arc::new(GpuProgramFrame {
            size,
            bytes,
            allocation,
        });
        let old = self.current.write().replace(frame);
        drop(old);
        Ok(())
    }
    /// Stop drawing until another input is published.
    pub fn clear(&self) {
        let old = self.current.write().take();
        drop(old);
    }
    /// Read the latest coherent input.
    pub fn snapshot(&self) -> Option<Arc<GpuProgramFrame>> {
        self.current.read().clone()
    }
}
