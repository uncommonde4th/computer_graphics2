#version 450

layout(location = 0) in vec3 fragPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

// Set 0 - данные сцены
layout(set = 0, binding = 0) uniform SceneData {
  mat4 viewProjection;
  vec4 cameraPosition;
  vec4 ambient;
  vec4 sunDirection;
  vec4 sunColor;
  ivec4
      counts;  // x - точечные, y - прожекторные, z - тень от прожектора 0 включена
  mat4 sunViewProjection;
  mat4 spotViewProjection;
}
scene;

struct PointLight {
  vec4 position;
  vec4 color;
};

struct SpotLight {
  vec4 position;
  vec4 direction;
  vec4 color;
  vec4 cone;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
  PointLight data[];
}
pointLights;

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
  SpotLight data[];
}
spotLights;

// Set 1 - материал: динамический uniform буфер с данными модели и текстура альбедо
layout(set = 1, binding = 0) uniform ModelData {
  mat4 model;
  mat4 normalMatrix;
  vec4 albedo;
  vec4 specular;
}
object;

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;

// Push константы: включают нетривиальное сэмплирование для объекта
layout(push_constant) uniform PushConstants {
  uint effect;
  float time;
}
pc;

// Карты теней: sampler2DShadow сам сравнивает глубину фрагмента с глубиной из карты
layout(set = 0, binding = 3) uniform sampler2DShadow sunShadowMap;
layout(set = 0, binding = 4) uniform sampler2DShadow spotShadowMap;

// Возвращает долю света, дошедшую до точки: 1 - свет, 0 - тень
float shadowVisibility(sampler2DShadow shadowMap, mat4 lightViewProjection) {
  // Позиция точки с точки зрения источника света
  vec4 lightClip = lightViewProjection * vec4(fragPosition, 1.0);
  if (lightClip.w <= 0.0) {
    return 1.0;
  }

  vec3 lightNdc = lightClip.xyz / lightClip.w;

  // Вне области карты теней света считаем, что тени нет
  if (any(greaterThan(abs(lightNdc.xy), vec2(1.0))) || lightNdc.z < 0.0 ||
      lightNdc.z > 1.0) {
    return 1.0;
  }

  // NDC [-1; 1] -> текстурные координаты [0; 1]; третья компонента - глубина для сравнения
  vec2 uv = lightNdc.xy * 0.5 + 0.5;
  return textureLod(shadowMap, vec3(uv, lightNdc.z), 0.0);
}

vec3 blinnPhong(vec3 normal, vec3 viewDir, vec3 lightDir, vec3 radiance,
                vec3 albedo) {
  float diffuse = max(dot(normal, lightDir), 0.0);

  float specular = 0.0;
  if (diffuse > 0.0) {
    vec3 halfDir = normalize(lightDir + viewDir);
    specular = pow(max(dot(normal, halfDir), 0.0), object.specular.w);
  }

  return radiance * (albedo * diffuse + object.specular.rgb * specular);
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
  // Маркеры источников и конусы рисуются постоянным цветом, без освещения и без текстуры
  if (object.specular.w == 0.0) {
    outColor = vec4(object.albedo.rgb, 1.0);
    return;
  }

  vec3 albedo;
  if (pc.effect != 0u) {
    float t = pc.time;

    // 1) Вобблинг: координаты колеблются синусоидами, картинка дрожит
    vec2 wobble = vec2(sin(fragTexCoord.y * 12.0 + t * 2.0),
                       cos(fragTexCoord.x * 12.0 + t * 1.7)) *
                  0.03;
    vec3 wobbled = texture(albedoTexture, fragTexCoord + wobble).rgb;

    // 2) Широкоугольный эффект (бочкообразное искажение) относительно центра грани,
    //    сила искажения меняется со временем
    vec2 centered = fragTexCoord - 0.5;
    float k = 1.0 + sin(t);
    vec2 fisheyeCoord = 0.5 + centered * (1.0 + k * dot(centered, centered));
    vec3 fisheye = texture(albedoTexture, fisheyeCoord).rgb;

    // 3) Матовое стекло: несколько выборок вокруг точки со случайными смещениями,
    //    радиус разброса пульсирует со временем
    float radius = 0.02 + 0.015 * sin(t * 1.3);
    vec3 frosted = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
      vec2 seed = fragTexCoord * 512.0 + float(i) * 17.0;
      vec2 offset = vec2(hash(seed), hash(seed + 7.3)) - 0.5;
      frosted +=
          texture(albedoTexture, fragTexCoord + offset * radius * 2.0).rgb;
    }
    frosted *= 0.25;

    // Смешиваем три выборки одной и той же текстуры, веса зависят от времени
    albedo = mix(mix(wobbled, fisheye, 0.5 + 0.5 * sin(t * 0.7)), frosted, 0.5);

    // Модуляция цвета, тоже зависит от времени
    albedo *= 0.6 + 0.4 * vec3(sin(t), sin(t + 2.094), sin(t + 4.188));
  } else {
    albedo = texture(albedoTexture, fragTexCoord).rgb;
  }

  vec3 normal = normalize(fragNormal);
  vec3 viewDir = normalize(scene.cameraPosition.xyz - fragPosition);

  vec3 color = scene.ambient.rgb * scene.ambient.w * albedo;

  vec3 sunDir = normalize(-scene.sunDirection.xyz);
  float sunVisibility = shadowVisibility(sunShadowMap, scene.sunViewProjection);
  color +=
      sunVisibility * blinnPhong(normal, viewDir, sunDir,
                                 scene.sunColor.rgb * scene.sunColor.w, albedo);

  for (int i = 0; i < scene.counts.x; ++i) {
    PointLight light = pointLights.data[i];

    vec3 toLight = light.position.xyz - fragPosition;
    float dist2 = max(dot(toLight, toLight), 0.0001);
    vec3 lightDir = toLight * inversesqrt(dist2);

    float attenuation = 1.0 / dist2;

    color += blinnPhong(normal, viewDir, lightDir,
                        light.color.rgb * light.color.w * attenuation, albedo);
  }

  for (int i = 0; i < scene.counts.y; ++i) {
    SpotLight light = spotLights.data[i];

    vec3 toLight = light.position.xyz - fragPosition;
    float dist2 = max(dot(toLight, toLight), 0.0001);
    vec3 lightDir = toLight * inversesqrt(dist2);

    float attenuation = 1.0 / dist2;

    float cosAngle = dot(-lightDir, normalize(light.direction.xyz));
    float cosInner = cos(radians(light.cone.x));
    float cosOuter = cos(radians(light.cone.y));

    float edge = clamp((cosAngle - cosOuter) / max(cosInner - cosOuter, 0.0001),
                       0.0, 1.0);

    // Тень отбрасывает только первый прожектор
    float spotVisibility = 1.0;
    if (i == 0 && scene.counts.z != 0) {
      spotVisibility =
          shadowVisibility(spotShadowMap, scene.spotViewProjection);
    }

    color += blinnPhong(
        normal, viewDir, lightDir,
        light.color.rgb * light.color.w * attenuation * edge * spotVisibility,
        albedo);
  }

  outColor = vec4(color, 1.0);
}