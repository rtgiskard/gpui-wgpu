// Draw a straight-alpha program output into the same target as ordinary UI.
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) opacity: f32,
}
@vertex fn vertex(@builtin(vertex_index) i: u32, @location(0) rect: vec4f,
    @location(1) clip: vec4f, @location(2) params: vec4f) -> Vertex {
    let p = mix(clip.xy,clip.zw,vec2f(f32(i&1u),f32(i>>1u)));
    let pos = p / params.xy * vec2f(2.,-2.) + vec2f(-1.,1.);
    return Vertex(vec4f(pos,0.,1.), (p-rect.xy)/rect.zw, params.z);
}
@fragment fn fragment(v: Vertex) -> @location(0) vec4f {
    let sampled = textureSample(image,linear_sampler,v.uv);
    let alpha = sampled.a*v.opacity;
    return vec4f(sampled.rgb*alpha,alpha);
}
