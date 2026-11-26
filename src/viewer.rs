//! Live viewer: a winit window that steps the simulation and draws u every frame.
 
use std::sync::Arc;
use std::time::Instant;
 
use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};
 
use crate::gpu::Gpu;
use crate::rd::{FHNParameters, NX, NY, SimConfig, Simulation, time_derivatives};
use crate::tracker::{Linker, Point, find_singularities};
 
pub fn run(config: SimConfig) -> anyhow::Result<()> {
    let event_loop = EventLoop::new()?;
    let mut app = App { config, state: None };
    event_loop.run_app(&mut app)?;
    Ok(())
}
 
struct App {
    config: SimConfig,
    state: Option<State>,
}
 
struct State {
    gpu: Gpu,
    sim: Simulation,
    renderer: Renderer,
    steps_per_frame: u32,
    paused: bool,
    tracking: bool,            // run the tracker every frame (toggle with T)
    tip_count: Option<usize>,  // shown in the title while tracking
    linker: Linker,            // keeps each singularity's id from frame to frame
    csv: Option<std::io::BufWriter<std::fs::File>>, // open while tracking; one row per tip
    // for the FPS readout in the title bar
    last_title_update: Instant,
    frames_since_update: u32,
}
 
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return; // desktop calls this once; mobile/web can call it again
        }
 
        // 1. window, wrapped in Arc so the surface and Gpu can share it
        let attrs = Window::default_attributes()
            .with_title("FitzHugh–Nagumo")
            .with_inner_size(winit::dpi::LogicalSize::new(768.0, 768.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
 
        // 2. GPU from the window (async -> block_on, winit callbacks aren't async)
        let gpu = pollster::block_on(Gpu::new(window)).expect("GPU init");
 
        // 3. simulation and renderer from the *window's* device
        let sim = Simulation::new(&gpu.device, &gpu.queue, FHNParameters::default(), self.config);
        let renderer = Renderer::new(&gpu, &sim);
 
        self.state = Some(State {
            gpu,
            sim,
            renderer,
            steps_per_frame: 64,
            paused: false,
            tracking: false,
            tip_count: None,
            linker: Linker::new(MAX_TIP_JUMP),
            csv: None,
            last_title_update: Instant::now(),
            frames_since_update: 0,
        });
    }
 
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };
 
        match event {
            WindowEvent::CloseRequested => {
                state.stop_csv();
                event_loop.exit();
            }
 
            WindowEvent::Resized(size) => {
                state.gpu.resize(size.width, size.height);
                state.renderer.update_view(&state.gpu);
            }
 
            WindowEvent::KeyboardInput {
                event: KeyEvent { physical_key: PhysicalKey::Code(key), state: ElementState::Pressed, .. },
                ..
            } => match key {
                KeyCode::Escape => {
                    state.stop_csv();
                    event_loop.exit();
                }
                KeyCode::Space => state.paused = !state.paused,
                KeyCode::ArrowUp => state.steps_per_frame = (state.steps_per_frame * 2).min(4096),
                KeyCode::ArrowDown => state.steps_per_frame = (state.steps_per_frame / 2).max(1),
                KeyCode::KeyR => {
                    state.sim.reset(&state.gpu.queue);
                    state.renderer.clear_trail(&state.gpu);
                    if state.tracking {
                        state.stop_csv(); // the reset run starts a new file
                        state.start_csv();
                    }
                }
                KeyCode::KeyT => state.toggle_tracking(),
                KeyCode::KeyC => state.renderer.clear_trail(&state.gpu),
                _ => {}
            },
 
            WindowEvent::RedrawRequested => {
                if let Err(e) = state.frame() {
                    log::error!("{e}");
                    event_loop.exit();
                }
            }
 
            _ => {}
        }
    }
 
    // keep frames coming
    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            state.gpu.window.request_redraw();
        }
    }
}
 
impl State {
    fn frame(&mut self) -> anyhow::Result<()> {
        // 1. next image to draw into
        let frame = match self.gpu.surface.get_current_texture() {
            Ok(frame) => frame,
            // resize, display change, sleep: reconfigure and try next frame
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                let (w, h) = (self.gpu.config.width, self.gpu.config.height);
                self.gpu.resize(w, h);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()), // skip this frame
            Err(e) => anyhow::bail!("surface error: {e}"),
        };
        let target = frame.texture.create_view(&Default::default());
 
        // 2. one encoder: N simulation steps, then the draw
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        if !self.paused {
            self.sim.step(&mut encoder, self.steps_per_frame);
        }
        self.renderer.draw(&mut encoder, &target, self.sim.current());
 
        // 3. submit and show
        self.gpu.queue.submit([encoder.finish()]);
        self.gpu.window.pre_present_notify();
        frame.present();
 
        if self.tracking && !self.paused {
            self.track();
        }
        self.update_title();
        Ok(())
    }
 
    /// Read the state back, compute du/dt and dv/dt, and find where their
    /// zero level sets cross.
    fn find_tips(&self) -> anyhow::Result<Vec<Point>> {
        let state = self.sim.read_back(&self.gpu.device, &self.gpu.queue)?;
        let (du, dv) = time_derivatives(&state, &self.sim.params(), self.sim.config().stencil);
        Ok(find_singularities(&du, &dv, NX as usize, NY as usize))
    }
 
    /// Find the tips and hand them to the renderer (ring + trail).
    fn track(&mut self) -> Vec<Point> {
        let tips = self.find_tips().unwrap_or_else(|e| {
            log::error!("tracking failed: {e}");
            Vec::new()
        });
        self.renderer.show_tips(&self.gpu, &tips);
        self.tip_count = Some(tips.len());
 
        let t = self.sim.steps_taken() as f32 * self.sim.config().dt;
        let ids = self.linker.link(&tips);
        if let Some(file) = self.csv.as_mut() {
            use std::io::Write;
            let mut result = Ok(());
            for (&id, &[x, y]) in ids.iter().zip(&tips) {
                result = result.and_then(|_| writeln!(file, "{t},{id},{x},{y}"));
            }
            // flush every frame: the rows are on disk even if the program is killed
            if let Err(e) = result.and_then(|_| file.flush()) {
                eprintln!("could not write {TIPS_CSV}: {e}");
                self.csv = None;
            }
        }
        tips
    }
 
    /// Create tips.csv (overwriting any old one) and write the header.
    fn start_csv(&mut self) {
        use std::io::Write;
        let path = std::env::current_dir().map(|d| d.join(TIPS_CSV)).unwrap_or_else(|_| TIPS_CSV.into());
        let opened = std::fs::File::create(&path).and_then(|f| {
            let mut w = std::io::BufWriter::new(f);
            writeln!(w, "t,id,x,y")?;
            Ok(w)
        });
        match opened {
            Ok(w) => {
                println!("recording tips to {}", path.display());
                self.csv = Some(w);
            }
            Err(e) => eprintln!("could not create {}: {e}", path.display()),
        }
        self.linker.reset();
    }
 
    /// Flush and close tips.csv, if it is open.
    fn stop_csv(&mut self) {
        if let Some(mut w) = self.csv.take() {
            use std::io::Write;
            match w.flush() {
                Ok(()) => println!("{TIPS_CSV} closed"),
                Err(e) => eprintln!("could not finish {TIPS_CSV}: {e}"),
            }
        }
    }
 
    fn toggle_tracking(&mut self) {
        self.tracking = !self.tracking;
        println!("tracking {}", if self.tracking { "ON" } else { "OFF" });
        if self.tracking {
            self.start_csv();
            let tips = self.track(); // show them now, even if paused
            let t = self.sim.steps_taken() as f32 * self.sim.config().dt;
            println!("t = {t:.1}: {} singularities", tips.len());
            for [x, y] in &tips {
                println!("  ({x:.2}, {y:.2})");
            }
        } else {
            self.renderer.show_tips(&self.gpu, &[]); // hide the rings, keep the trail
            self.tip_count = None;
            self.stop_csv();
        }
    }
 
    fn update_title(&mut self) {
        self.frames_since_update += 1;
        let elapsed = self.last_title_update.elapsed().as_secs_f32();
        if elapsed >= 0.5 {
            let fps = self.frames_since_update as f32 / elapsed;
            let cfg = self.sim.config();
            let t = self.sim.steps_taken() as f32 * cfg.dt;
            let status = if self.paused { "  [paused]" } else { "" };
            let tips = self.tip_count.map(|n| format!("  |  {n} tips")).unwrap_or_default();
            self.gpu.window.set_title(&format!(
                "FitzHugh–Nagumo  {:?}, {}-pt  t = {t:.0}  |  {} steps/frame  |  {fps:.0} fps{tips}{status}",
                cfg.integrator,
                cfg.stencil.points(),
                self.steps_per_frame
            ));
            self.last_title_update = Instant::now();
            self.frames_since_update = 0;
        }
    }
}
 
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ViewUniform {
    window: [f32; 2],
    grid: [f32; 2],
}
 
/// Largest distance (grid texels) a tip may move between two tracked frames
/// and still count as the same singularity.
const MAX_TIP_JUMP: f32 = 10.0;
const TIPS_CSV: &str = "tips.csv";
 
/// Must match `Tips` in display.wgsl.
const MAX_TIPS: usize = 32;
const RING_RADIUS_PX: f32 = 10.0;
 
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TipsUniform {
    count: u32,
    radius: f32,
    _pad: [f32; 2], // the WGSL array starts at a 16-byte boundary
    pos: [[f32; 4]; MAX_TIPS],
}
 
struct Renderer {
    pipeline: wgpu::RenderPipeline,
    view_buffer: wgpu::Buffer,
    tips_buffer: wgpu::Buffer,
    trail_texture: wgpu::Texture, // one byte per grid texel, 255 = visited
    trail: Vec<u8>,               // CPU copy, uploaded when it changes
    bind_groups: [wgpu::BindGroup; 2], // one per simulation texture
}
 
impl Renderer {
    fn new(gpu: &Gpu, sim: &Simulation) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::include_wgsl!("display.wgsl"));
 
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Display"),
            layout: None, // derived from the shader
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[], // vertices come from vertex_index
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: gpu.config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
 
        let view_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("View Uniform"),
            contents: bytemuck::bytes_of(&view_uniform(gpu)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
 
        let tips_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Tips Uniform"),
            contents: bytemuck::bytes_of(&TipsUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
 
        let trail_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Tip trail"),
            size: wgpu::Extent3d { width: NX, height: NY, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }); // new textures start zeroed: no trail
        let trail_view = trail_texture.create_view(&Default::default());
 
        let layout = pipeline.get_bind_group_layout(0);
        let make_bind_group = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Display bind group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: view_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: tips_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&trail_view) },
                ],
            })
        };
        let views = sim.views();
        let bind_groups = [make_bind_group(&views[0]), make_bind_group(&views[1])];
 
        Self {
            pipeline,
            view_buffer,
            tips_buffer,
            trail_texture,
            trail: vec![0; (NX * NY) as usize],
            bind_groups,
        }
    }
 
    /// Ring the given tips and add them to the trail.
    fn show_tips(&mut self, gpu: &Gpu, tips: &[Point]) {
        let mut uniform = TipsUniform::zeroed();
        uniform.count = tips.len().min(MAX_TIPS) as u32;
        uniform.radius = RING_RADIUS_PX;
        for (slot, &[x, y]) in uniform.pos.iter_mut().zip(tips) {
            *slot = [x, y, 0.0, 0.0];
        }
        gpu.queue.write_buffer(&self.tips_buffer, 0, bytemuck::bytes_of(&uniform));
 
        if tips.is_empty() {
            return;
        }
        for &[x, y] in tips {
            let (tx, ty) = (x.round() as usize, y.round() as usize);
            if tx < NX as usize && ty < NY as usize {
                self.trail[ty * NX as usize + tx] = 255;
            }
        }
        self.upload_trail(gpu);
    }
 
    fn clear_trail(&mut self, gpu: &Gpu) {
        self.trail.fill(0);
        self.upload_trail(gpu);
    }
 
    fn upload_trail(&self, gpu: &Gpu) {
        gpu.queue.write_texture(
            self.trail_texture.as_image_copy(),
            &self.trail,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(NX), rows_per_image: Some(NY) },
            self.trail_texture.size(),
        );
    }
 
    /// Call after a resize so the letterboxing uses the new window size.
    fn update_view(&self, gpu: &Gpu) {
        gpu.queue.write_buffer(&self.view_buffer, 0, bytemuck::bytes_of(&view_uniform(gpu)));
    }
 
    fn draw(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, current: usize) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Display pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_groups[current], &[]);
        pass.draw(0..3, 0..1); // the full-screen triangle
    }
}
 
fn view_uniform(gpu: &Gpu) -> ViewUniform {
    ViewUniform {
        window: [gpu.config.width as f32, gpu.config.height as f32],
        grid: [NX as f32, NY as f32],
    }
}