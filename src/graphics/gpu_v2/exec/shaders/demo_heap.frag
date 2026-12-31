#version 450
// As demo.frag, but the textures come from the image heap in set 1, at the slots in heap_index.
layout(constant_id = 0) const uint HEAP_SLOTS = 64;
layout(set = 0, binding = 0, std430) readonly buffer Data { uint data[]; };
layout(set = 1, binding = 0) uniform sampler2D heap[HEAP_SLOTS];
layout(push_constant) uniform Push {
	float extent;
	uint color_index;
	float tex_weight;
	uint pad;
	uvec4 heap_index;
} pc;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
	vec4 sum = texture(heap[pc.heap_index.x], uv) + texture(heap[pc.heap_index.y], uv) +
	           texture(heap[pc.heap_index.z], uv) + texture(heap[pc.heap_index.w], uv);
	color = unpackUnorm4x8(data[pc.color_index]) + sum * pc.tex_weight;
}
