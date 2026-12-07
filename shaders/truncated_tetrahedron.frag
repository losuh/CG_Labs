#version 450 core

layout(location = 0) in vec3 world_position;
layout(location = 1) flat in vec3 world_normal;
layout(location = 0) out vec4 out_color;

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

void main() {
    vec3 normal = normalize(world_normal);
    vec3 light_dir = scene.direction_to_light.xyz;
    vec3 view_dir = scene.camera_backward_and_orthographic.w > 0.0
        ? scene.camera_backward_and_orthographic.xyz
        : normalize(scene.camera_position.xyz - world_position);

    vec3 ambient = scene.albedo.rgb * scene.ambient_color_and_intensity.rgb
        * scene.ambient_color_and_intensity.a;
    float diffuse = max(dot(normal, light_dir), 0.0);
    float specular = 0.0;
    if (diffuse > 0.0) {
        vec3 halfway = light_dir + view_dir;
        halfway /= max(length(halfway), 0.00001);
        specular = pow(max(dot(normal, halfway), 0.0), scene.specular_color_and_shininess.a);
    }

    vec3 light = scene.light_color_and_intensity.rgb * scene.light_color_and_intensity.a;
    vec3 direct = light * (scene.albedo.rgb * diffuse + scene.specular_color_and_shininess.rgb * specular);
    out_color = vec4(ambient + direct, 1.0);
}
