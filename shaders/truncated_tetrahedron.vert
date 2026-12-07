#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

layout(std140, set = 0, binding = 0) uniform GlobalUniforms {
    mat4 model;
    mat4 view_projection;
    vec4 camera_position;
    vec4 camera_backward_and_orthographic;
    vec4 direction_to_light;
    vec4 light_color_and_intensity;
    vec4 ambient_color_and_intensity;
    vec4 albedo;
    vec4 specular_color_and_shininess;
} scene;

layout(location = 0) out vec3 world_position;
layout(location = 1) flat out vec3 world_normal;

void main() {
    vec4 position = scene.model * vec4(in_position, 1.0);
    world_position = position.xyz;
    // Матрица модели содержит только повороты.
    world_normal = mat3(scene.model) * in_normal;
    gl_Position = scene.view_projection * position;
}
