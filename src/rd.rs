use bytemuck::{Pod, Zeroable};
use flume::bounded;
use wgpu::util::{BufferInitDescriptor, DeviceExt, TextureDataOrder};
 
// ---------------------------------------------------------------------------
// Uniforms (must match the structs in FitzHughNagumo.wgsl)
// ---------------------------------------------------------------------------
 
// group 0 binding 0
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TimeUniform {
    pub dt: f32,
    pub _pad: [f32; 3], // uniform buffers: keep sizes a multiple of 16 bytes
}
 
// group 0 binding 1
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FHNParameters {
    pub du_rate: f32,
    pub a: f32,
    pub b: f32,
    pub c1: f32,
    pub c2: f32,
    pub d: f32,
    pub _pad: [f32; 2],
}
 
impl Default for FHNParameters {
    fn default() -> Self {
        Self { du_rate: 1.0, a: 0.1, b: 0.01, c1: 1.0, c2: 1.0, d: 1.0, _pad: [0.0; 2] }
    }
}
 
// ---------------------------------------------------------------------------
// Grid
// ---------------------------------------------------------------------------
 
pub const NX: u32 = 512;
pub const NY: u32 = 512;
const WORKGROUP: u32 = 16; // must match @workgroup_size(16, 16) in the shader
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const BYTES_PER_TEXEL: u32 = 16; // 4 x f32
 
/// One texel of state: (u, v, unused, unused).
pub type Texel = [f32; 4];
 
// ---------------------------------------------------------------------------
// Run-time choices (set from the command line in main.rs)
// ---------------------------------------------------------------------------
 
#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Integrator {
    /// Forward Euler, 1 pass per step
    Euler,
    /// Heun (explicit trapezoidal RK2), 2 passes per step
    Heun,
}
 
#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Stencil {
    /// 5-point cross
    #[value(name = "5")]
    Five,
    /// 9-point isotropic (cross + diagonals)
    #[value(name = "9")]
    Nine,
}
 
impl Stencil {
    pub fn points(self) -> u32 {
        match self {
            Stencil::Five => 5,
            Stencil::Nine => 9,
        }
    }
}
 
#[derive(Copy, Clone, Debug)]
pub struct SimConfig {
    pub integrator: Integrator,
    pub stencil: Stencil,
    pub dt: f32,
}
 
impl Default for SimConfig {
    fn default() -> Self {
        Self { integrator: Integrator::Euler, stencil: Stencil::Nine, dt: 0.05 }
    }
}
 
/// One compute pass of a time step: a pipeline plus a bind group for each
/// ping-pong direction ([0] when A is newest, [1] when B is newest).
struct Stage {
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
}
 
// ---------------------------------------------------------------------------
// Simulation: owns the GPU resources, but not the device.
// Works the same headless or inside the live viewer.
// ---------------------------------------------------------------------------
 
pub struct Simulation {
    config: SimConfig,
    params: FHNParameters,
    stages: Vec<Stage>, // run in order every step
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    _mid_texture: wgpu::Texture, // Heun predictor (u*, v*, k1_u, k1_v); unused by Euler
    _time_buffer: wgpu::Buffer,
    _params_buffer: wgpu::Buffer,
    current: usize, // index of the texture holding the newest state
    steps_taken: u64,
}
 
impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, params: FHNParameters, config: SimConfig) -> Self {
        // --- shader; the stencil is baked in as a pipeline-overridable constant ---
        let shader = device.create_shader_module(wgpu::include_wgsl!("FitzHughNagumo.wgsl"));
        let constants = [("STENCIL", config.stencil.points() as f64)];
        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None, // derived per entry point from the bindings it uses
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: Default::default(),
            })
        };
 
        // --- uniform buffers ---
        let time_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Time Uniform Buffer"),
            contents: bytemuck::cast_slice(&[TimeUniform { dt: config.dt, _pad: [0.0; 3] }]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let params_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("FHN Parameters Buffer"),
            contents: bytemuck::cast_slice(&[params]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
 
        // --- two textures for ping-pong ---
        let initial = initial_state(NX, NY);
        let make_texture = |label: &str| {
            device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: NX, height: NY, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING // read as tex_in / by the display
                        | wgpu::TextureUsages::STORAGE_BINDING   // written as tex_out
                        | wgpu::TextureUsages::COPY_SRC          // read back to the CPU
                        | wgpu::TextureUsages::COPY_DST,         // reset
                    view_formats: &[],
                },
                TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&initial),
            )
        };
        let textures = [make_texture("State A"), make_texture("State B")];
        let views = [
            textures[0].create_view(&Default::default()),
            textures[1].create_view(&Default::default()),
        ];
        let mid_texture = make_texture("Heun predictor");
        let mid_view = mid_texture.create_view(&Default::default());
 
        // --- stages ---
        // Every bind group has: 0 dt, 1 params, 2 tex_in (y_n), 3 tex_out,
        // and Heun's corrector also has 4 tex_mid (predictor + k1).
        let make_stage = |entry: &str, mid_in: bool, mid_out: bool| {
            let pipeline = make_pipeline(entry);
            let layout = pipeline.get_bind_group_layout(0);
            let make_bind_group = |src: usize| {
                let dst = if mid_out { &mid_view } else { &views[1 - src] };
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: time_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[src]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(dst) },
                ];
                if mid_in {
                    entries.push(wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&mid_view) });
                }
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(entry), layout: &layout, entries: &entries })
            };
            Stage { bind_groups: [make_bind_group(0), make_bind_group(1)], pipeline }
        };
        let stages = match config.integrator {
            Integrator::Euler => vec![make_stage("main_euler", false, false)],
            Integrator::Heun => vec![
                make_stage("heun_predict", false, true), // y_n -> mid
                make_stage("heun_correct", true, false), // y_n + mid -> y_{n+1}
            ],
        };
 
        Self {
            config,
            params,
            stages,
            textures,
            views,
            _mid_texture: mid_texture,
            _time_buffer: time_buffer,
            _params_buffer: params_buffer,
            current: 0,
            steps_taken: 0,
        }
    }
 
    /// Record `n` steps into the caller's encoder. Nothing runs until the
    /// caller submits, so steps and drawing can share one submission.
    pub fn step(&mut self, encoder: &mut wgpu::CommandEncoder, n: u32) {
        for _ in 0..n {
            // pass boundaries guarantee each stage finished writing before the next reads
            for stage in &self.stages {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("FHN stage"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&stage.pipeline);
                pass.set_bind_group(0, &stage.bind_groups[self.current], &[]);
                pass.dispatch_workgroups(NX.div_ceil(WORKGROUP), NY.div_ceil(WORKGROUP), 1);
            }
            self.current = 1 - self.current; // the texture just written is now the newest
        }
        self.steps_taken += n as u64;
    }
 
    /// Index (0 or 1) of the texture holding the newest state.
    pub fn current(&self) -> usize {
        self.current
    }
 
    pub fn views(&self) -> &[wgpu::TextureView; 2] {
        &self.views
    }
 
    pub fn steps_taken(&self) -> u64 {
        self.steps_taken
    }
 
    pub fn config(&self) -> SimConfig {
        self.config
    }
 
    pub fn params(&self) -> FHNParameters {
        self.params
    }
 
    /// Put the initial condition back into both textures.
    pub fn reset(&mut self, queue: &wgpu::Queue) {
        let initial = initial_state(NX, NY);
        for tex in &self.textures {
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&initial),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(NX * BYTES_PER_TEXEL),
                    rows_per_image: Some(NY),
                },
                tex.size(),
            );
        }
        self.current = 0;
        self.steps_taken = 0;
    }
 
    /// Copy the newest state to the CPU (blocks until the GPU is done).
    pub fn read_back(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> anyhow::Result<Vec<Texel>> {
        let latest = &self.textures[self.current];
 
        // texture-to-buffer copies need each row padded to 256 bytes
        let unpadded_row = NX * BYTES_PER_TEXEL;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
 
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback Buffer"),
            size: (padded_row * NY) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            latest.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(NY),
                },
            },
            latest.size(),
        );
        queue.submit([encoder.finish()]);
 
        let (tx, rx) = bounded(1);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device.poll(wgpu::PollType::Wait)?;
        rx.recv()??;
 
        let mut state = Vec::with_capacity((NX * NY) as usize);
        {
            let data = staging.slice(..).get_mapped_range();
            for row in data.chunks(padded_row as usize) {
                state.extend_from_slice(bytemuck::cast_slice::<u8, Texel>(&row[..unpadded_row as usize]));
            }
        }
        staging.unmap();
        Ok(state)
    }
}
 
/// Headless run: own device, no window. Handy for tests and benchmarks.
pub async fn run_headless(steps: u32, config: SimConfig) -> anyhow::Result<Vec<Texel>> {
    let instance = wgpu::Instance::new(&Default::default());
    let adapter = instance.request_adapter(&Default::default()).await?;
    let (device, queue) = adapter.request_device(&Default::default()).await?;
 
    let mut sim = Simulation::new(&device, &queue, FHNParameters::default(), config);
    let mut encoder = device.create_command_encoder(&Default::default());
    sim.step(&mut encoder, steps);
    queue.submit([encoder.finish()]);
    sim.read_back(&device, &queue)
}
 
/// du/dt and dv/dt on the CPU for a read-back state: the same right-hand
/// side as the shader (same stencil, same clamped no-flux boundary).
pub fn time_derivatives(state: &[Texel], params: &FHNParameters, stencil: Stencil) -> (Vec<f32>, Vec<f32>) {
    let (nx, ny) = (NX as i32, NY as i32);
    let u = |x: i32, y: i32| state[(y.clamp(0, ny - 1) * nx + x.clamp(0, nx - 1)) as usize][0];
 
    let mut du = Vec::with_capacity(state.len());
    let mut dv = Vec::with_capacity(state.len());
    for y in 0..ny {
        for x in 0..nx {
            let [uc, vc, ..] = state[(y * nx + x) as usize];
            let cross = u(x, y - 1) + u(x, y + 1) + u(x - 1, y) + u(x + 1, y);
            let lap = match stencil {
                Stencil::Five => cross - 4.0 * uc,
                Stencil::Nine => {
                    let diag = u(x - 1, y - 1) + u(x + 1, y - 1) + u(x - 1, y + 1) + u(x + 1, y + 1);
                    (4.0 * cross + diag - 20.0 * uc) / 6.0
                }
            };
            let p = params;
            du.push(p.du_rate * lap + p.c1 * uc * (uc - p.a) * (1.0 - uc) - p.c2 * uc * vc);
            dv.push(p.b * (uc - p.d * vc));
        }
    }
    (du, dv)
}
 
/// Cross-field stimulus: u excited on the left half, v refractory on the
/// bottom half. The broken wavefront curls into a spiral.
fn initial_state(nx: u32, ny: u32) -> Vec<Texel> {
    let mut state = vec![[0.0, 0.0, 0.0, 1.0]; (nx * ny) as usize];
    for y in 0..ny {
        for x in 0..nx {
            let i = (y * nx + x) as usize;
            if x < nx / 2 {
                state[i][0] = 1.0; // u
            }
            if y < ny / 2 {
                state[i][1] = 0.5; // v
            }
        }
    }
    state
}
 