#version 450
// Writes the packed RGBA8 colour data[color_index]. The textures are sampled and weighted by tex_weight.
layout(set = 0, binding = 0, std430) readonly buffer Data { uint data[]; };
layout(set = 0, binding = 1) uniform sampler2D tex1;
layout(set = 0, binding = 2) uniform sampler2D tex2;
layout(set = 0, binding = 3) uniform sampler2D tex3;
layout(set = 0, binding = 4) uniform sampler2D tex4;
layout(push_constant) uniform Push {
	float extent;
	uint color_index;
	float tex_weight;
	uint pad;
} pc;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
	vec4 sum = texture(tex1, uv) + texture(tex2, uv) + texture(tex3, uv) + texture(tex4, uv);
	color = unpackUnorm4x8(data[pc.color_index]) + sum * pc.tex_weight;
}
