// Bits 0 to 3 hold the source and three BC7 alpha tests at identical UVs.
struct Vertex {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) job: u32,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var quality: texture_2d<f32>;
@group(0) @binding(2) var grid: texture_2d<f32>;
@group(0) @binding(3) var contour: texture_2d<f32>;
@group(0) @binding(4) var filtered: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) job: u32) -> Vertex {
  let coord = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
  return Vertex(vec4f(coord[i], 0., 1.), job);
}
@fragment fn fs(v: Vertex) -> @location(0) u32 {
  let level = v.job & 15u;
  let mode = (v.job >> 4u) & 15u;
  let cutoff = (f32(v.job >> 8u) - 0.5) / 255.;
  let side = f32(512u >> level);
  // One, four or two pixels per texel along each axis.
  let p = v.pos.xy;
  let fixed = (p * 0.25 + 0.5) / side;
  let local = (p * 0.5 - vec2f(side * 0.5)) / side;
  let rotated = vec2f(0.8*local.x - 0.6*local.y,0.6*local.x + 0.8*local.y);
  let shifted = vec2f(0.5) + rotated + vec2f(0.223,0.711) / side;
  let oblique = vec2f(0.5) + rotated * vec2f(3.75,1.0) + vec2f(0.39,0.07) / side;
  let coords = array(p / side, fixed, fixed, shifted, shifted, shifted, oblique, oblique);
  let biases = array(0.,2.,2.5,1.,1.25,1.75,1.0,1.0);
  let uv = coords[mode];
  let bias = biases[mode];
  let a = textureSampleBias(source, filtered, uv, bias).a;
  let b = textureSampleBias(quality, filtered, uv, bias).a;
  let c = textureSampleBias(grid, filtered, uv, bias).a;
  let d = textureSampleBias(contour, filtered, uv, bias).a;
  return select(0u,1u,a>=cutoff) | select(0u,2u,b>=cutoff) |
         select(0u,4u,c>=cutoff) | select(0u,8u,d>=cutoff);
}
