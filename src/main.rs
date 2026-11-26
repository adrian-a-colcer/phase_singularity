use clap::Parser;
use phase_singularity::rd::{Integrator, SimConfig, Stencil};
 
/// FitzHugh–Nagumo reaction–diffusion viewer.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Time-integration scheme
    #[arg(short, long, value_enum, default_value_t = Integrator::Euler)]
    integrator: Integrator,
 
    /// Laplacian stencil size (number of points)
    #[arg(short, long, value_enum, default_value_t = Stencil::Nine)]
    stencil: Stencil,
 
    /// Time step
    #[arg(long, default_value_t = 0.05)]
    dt: f32,
}
 
fn main() -> anyhow::Result<()> {
    env_logger::init();
    let args = Args::parse();
 
    let config = SimConfig { integrator: args.integrator, stencil: args.stencil, dt: args.dt };
    phase_singularity::viewer::run(config)
}
 