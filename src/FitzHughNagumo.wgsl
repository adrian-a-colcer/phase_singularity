// FitzHugh-Nagumo model in 2D with a 5- or 9-point stencil for the Laplacian
// no-flux boundary conditions are implemented by clamping the texture coordinates to the valid range
 
// Set from Rust via PipelineCompilationOptions::constants (5 or 9)
override STENCIL: u32 = 9u;
 
struct TimeUniform {
  dt: f32,
}
 
struct FHNParameters {
  du_rate: f32,
  a: f32,
  b: f32,
  c1: f32,
  c2: f32,
  d: f32,
}
 
@group(0) @binding(0)
var<uniform> u_time : TimeUniform;
 
@group(0) @binding(1)
var<uniform> sys_params : FHNParameters;
 
// Textures: source (step n) and destination (step n + 1)
@group(0) @binding(2)
var tex_in : texture_2d<f32>;
 
@group(0) @binding(3)
var tex_out : texture_storage_2d<rgba32float, write>;
 
// Heun only: predictor state and first slope, stored as (u*, v*, k1_u, k1_v)
@group(0) @binding(4)
var tex_mid : texture_2d<f32>;
 
fn fhn_system_rhs(u: f32, v: f32, lap_u: f32) -> vec2<f32> {
  let du = sys_params.du_rate * lap_u 
         + sys_params.c1 * u * (u - sys_params.a) * (1.0 - u)
         - sys_params.c2 * u * v;
 
  let dv = sys_params.b * (u - sys_params.d * v);
 
  return vec2<f32>(du, dv);
}
 
fn nine_point_stencil_u(
  center: f32, up: f32,
  down: f32, left: f32,
  right: f32, up_left: f32,
  up_right: f32, down_left: f32,
  down_right: f32,
) -> f32 {
  let cross_term = 4.0 * (up + down + left + right);
  let diag_term = up_left + up_right + down_left + down_right;
  let laplace = (cross_term + diag_term - 20.0 * center) / 6.0;
  return laplace;
}
 
fn five_point_stencil_u(center: f32, up: f32, down: f32, left: f32, right: f32) -> f32 {
  return up + down + left + right - 4.0 * center;
}
 
// Clamped texel fetch (no-flux boundaries). Works on any state texture.
fn read_texel(tex: texture_2d<f32>, x_y: vec2<i32>) -> vec4<f32> {
  let dims = textureDimensions(tex);
  let x = clamp(x_y.x, 0, i32(dims.x) - 1);
  let y = clamp(x_y.y, 0, i32(dims.y) - 1);
  return textureLoad(tex, vec2<i32>(x, y), 0);
}
 
fn laplacian_u(tex: texture_2d<f32>, center_u: f32, x_y: vec2<i32>) -> f32 {
  let up         = read_texel(tex, x_y + vec2<i32>( 0, -1)).x;
  let down       = read_texel(tex, x_y + vec2<i32>( 0,  1)).x;
  let left       = read_texel(tex, x_y + vec2<i32>(-1,  0)).x;
  let right      = read_texel(tex, x_y + vec2<i32>( 1,  0)).x;
 
  if (STENCIL == 5u) {
    return five_point_stencil_u(center_u, up, down, left, right);
  }
 
  let up_left    = read_texel(tex, x_y + vec2<i32>(-1, -1)).x;
  let up_right   = read_texel(tex, x_y + vec2<i32>( 1, -1)).x;
  let down_left  = read_texel(tex, x_y + vec2<i32>(-1,  1)).x;
  let down_right = read_texel(tex, x_y + vec2<i32>( 1,  1)).x;
 
  return nine_point_stencil_u(
      center_u, up, down, left, right,
      up_left, up_right, down_left, down_right
  );
}
 
// f(y) at one cell of a given state texture
fn rhs_at(tex: texture_2d<f32>, x_y: vec2<i32>) -> vec2<f32> {
  let u_v = read_texel(tex, x_y).rg;
  return fhn_system_rhs(u_v.x, u_v.y, laplacian_u(tex, u_v.x, x_y));
}
 
// Single-pass Forward Euler step: y_{n+1} = y_n + dt * f(y_n)
@compute @workgroup_size(16, 16)
fn main_euler(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(tex_in);
  if (gid.x >= dims.x || gid.y >= dims.y) {
      return;
  }
  let x_y = vec2<i32>(i32(gid.x), i32(gid.y));
 
  let y_n = read_texel(tex_in, x_y).rg;
  let k1 = rhs_at(tex_in, x_y);
  let y_next = y_n + u_time.dt * k1;
 
  textureStore(tex_out, x_y, vec4<f32>(y_next, 0.0, 1.0));
}
 
// Heun pass 1 (predictor): y* = y_n + dt * k1, with k1 = f(y_n).
// Writes (y*, k1) to the intermediate texture.
@compute @workgroup_size(16, 16)
fn heun_predict(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(tex_in);
  if (gid.x >= dims.x || gid.y >= dims.y) {
      return;
  }
  let x_y = vec2<i32>(i32(gid.x), i32(gid.y));
 
  let y_n = read_texel(tex_in, x_y).rg;
  let k1 = rhs_at(tex_in, x_y);
  let y_star = y_n + u_time.dt * k1;
 
  textureStore(tex_out, x_y, vec4<f32>(y_star, k1));
}
 
// Heun pass 2 (corrector): y_{n+1} = y_n + dt/2 * (k1 + k2), with k2 = f(y*).
// The Laplacian of y* needs neighbours, which is why this is a separate pass.
@compute @workgroup_size(16, 16)
fn heun_correct(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(tex_in);
  if (gid.x >= dims.x || gid.y >= dims.y) {
      return;
  }
  let x_y = vec2<i32>(i32(gid.x), i32(gid.y));
 
  let y_n = read_texel(tex_in, x_y).rg;
  let k1 = read_texel(tex_mid, x_y).ba;
  let k2 = rhs_at(tex_mid, x_y);
  let y_next = y_n + 0.5 * u_time.dt * (k1 + k2);
 
  textureStore(tex_out, x_y, vec4<f32>(y_next, 0.0, 1.0));
}
 