#version 450

// Для карты теней нужна только позиция вершины
layout(location = 0) in vec3 inPosition;

// Set 1, binding 0 - динамический uniform буфер моделей (нужна только матрица модели)
layout(set = 1, binding = 0) uniform ModelData {
  mat4 model;
  mat4 normalMatrix;
  vec4 albedo;
  vec4 specular;
}
object;

// Матрица "вид-проекция" источника света (первые 16 байт заняты фрагментными константами)
layout(push_constant) uniform ShadowPush {
  layout(offset = 16) mat4 lightViewProjection;
}
shadow;

void main() {
  gl_Position =
      shadow.lightViewProjection * object.model * vec4(inPosition, 1.0);
}