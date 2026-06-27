import os
import sys

# Настройка прокси ДО импорта всех библиотек
os.environ["HTTP_PROXY"] = "socks5h://127.0.0.1:10808"
os.environ["HTTPS_PROXY"] = "socks5h://127.0.0.1:10808"
os.environ["ALL_PROXY"] = "socks5h://127.0.0.1:10808"
os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"

import torch
import gradio as gr
from PIL import Image
import trimesh
import pyvista as pv

# Папка для сохранения готовых моделей
output_dir = "My_LowPoly_Models"
os.makedirs(output_dir, exist_ok=True)

print("Инициализация Stable Fast 3D (SF3D)...")
try:
    from sf3d.system import SF3D
    # Автоматическое скачивание и загрузка модели с Hugging Face
    # Для этого потребуется токен (huggingface-cli login)
    model = SF3D.from_pretrained(
        "stabilityai/stable-fast-3d",
        config_name="config.yaml",
        weight_name="model.safetensors"
    )
    
    # RTX 3050 имеет 8GB VRAM. SF3D занимает около 6-7GB, поэтому он отлично поместится в память.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Модель успешно загружена на {device}.")
except Exception as e:
    import traceback
    with open("c:\\stable3d\\error.log", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
    print(f"ОШИБКА при загрузке модели: {e}")
    model = None



def generate_3d_model(
    input_image, 
    target_poly_count, 
    output_format, 
    tex_res, 
    remesh_alg, 
    estimate_illumination, 
    remove_bg, 
    flat_shading, 
    export_textures, 
    progress=gr.Progress()
):
    if input_image is None:
        return "Пожалуйста, загрузите картинку.", None
        
    if model is None:
        return "Ошибка: Модель SF3D не загружена. Проверьте консоль.", None
        
    try:
        progress(0.1, desc="Подготовка изображения...")
        
        from sf3d.utils import resize_foreground
        
        input_image = input_image.convert("RGBA")
        if remove_bg:
            import rembg
            from sf3d.utils import remove_background
            rembg_session = rembg.new_session()
            input_image = remove_background(input_image, rembg_session)
            
        input_image = resize_foreground(input_image, 0.85)
        
        progress(0.3, desc="Генерация 3D (SF3D - Inference)...")
        
        # Уникальная папка для результатов
        output_dir = os.path.abspath("c:\\stable3d\\My_LowPoly_Models")
        os.makedirs(output_dir, exist_ok=True)
        
        # Генерация и ремешинг
        with torch.no_grad():
            from contextlib import nullcontext
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else nullcontext():
                
                # Настройки встроенного ремешера
                target_vertex_count = (target_poly_count // 2) + 2 if remesh_alg != "none" else -1
                
                mesh, glob_dict = model.run_image(
                    [input_image],
                    bake_resolution=int(tex_res),
                    remesh=remesh_alg,
                    vertex_count=target_vertex_count,
                    estimate_illumination=estimate_illumination
                )
            
            if isinstance(mesh, list) or isinstance(mesh, tuple):
                mesh = mesh[0]
                
        progress(0.8, desc=f"Экспорт модели в формат {output_format}...")
        
        # Нормали
        mesh.fix_normals()
        
        # Применение плоского шейдинга (Flat Shading)
        if flat_shading:
            mesh.unmerge_vertices()
            
        # Экспорт текстур отдельно для геймдева (только при включении опции)
        tex_dir = os.path.join(output_dir, f"textures_{target_poly_count}")
        if export_textures:
            os.makedirs(tex_dir, exist_ok=True)
            try:
                if hasattr(mesh.visual, 'material'):
                    mat = mesh.visual.material
                    if hasattr(mat, 'baseColorTexture') and mat.baseColorTexture is not None:
                        albedo_path = os.path.join(tex_dir, "albedo.png")
                        mat.baseColorTexture.save(albedo_path, "PNG")
                    if hasattr(mat, 'normalTexture') and mat.normalTexture is not None:
                        normal_path = os.path.join(tex_dir, "normal.png")
                        mat.normalTexture.save(normal_path, "PNG")
                    
                    roughness = getattr(mat, 'roughnessFactor', 1.0)
                    metallic = getattr(mat, 'metallicFactor', 0.0)
                    
                    import json
                    with open(os.path.join(tex_dir, "pbr_parameters.json"), "w", encoding="utf-8") as pf:
                        json.dump({
                            "roughness": float(roughness),
                            "metallic": float(metallic)
                        }, pf, indent=4)
            except Exception as tex_err:
                print(f"Предупреждение при сохранении текстур: {tex_err}")
        
        # Итоговый файл для пользователя
        ext = output_format.lower()
        final_path = os.path.abspath(os.path.join(output_dir, f"sf3d_model_{target_poly_count}.{ext}"))
        
        if ext == "glb":
            mesh.export(final_path, include_normals=True)
            preview_path = final_path
        elif ext == "obj":
            # Trimesh сохранит .obj + .mtl + текстуру
            mesh.export(final_path)
            # Для Gradio Preview ОБЯЗАТЕЛЬНО нужен GLB, иначе текстура не отобразится (Gradio баг с OBJ)
            preview_path = os.path.abspath(os.path.join(output_dir, f"temp_preview.glb"))
            mesh.export(preview_path, include_normals=True)
        elif ext == "fbx":
            # Экспортируем временный GLB
            temp_glb_path = os.path.abspath(os.path.join(output_dir, f"temp_convert_{target_poly_count}.glb"))
            mesh.export(temp_glb_path, include_normals=True)
            
            # Конвертируем временный GLB в FBX с помощью aspose-3d
            import aspose.threed as a3d
            scene = a3d.Scene.from_file(temp_glb_path)
            options = a3d.formats.FbxSaveOptions(a3d.FileFormat.FBX7500_BINARY)
            options.embed_textures = True  # Встраиваем текстуры прямо в FBX
            scene.save(final_path, options)
            
            # Удаляем временный GLB
            if os.path.exists(temp_glb_path):
                os.remove(temp_glb_path)
                
            # Для Gradio Preview экспортируем стандартный GLB
            preview_path = os.path.abspath(os.path.join(output_dir, f"temp_preview.glb"))
            mesh.export(preview_path, include_normals=True)
            
        # Очищаем VRAM видеокарты
        import gc
        del mesh
        del glob_dict
        gc.collect()
        torch.cuda.empty_cache()

        progress(1.0, desc="Успешно завершено!")
        status_msg = f"Успешно!\nМодель сохранена в:\n{final_path}"
        if export_textures:
            status_msg += f"\nТекстуры экспортированы в:\n{tex_dir}"
        return status_msg, preview_path

    except Exception as e:
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
        return f"Произошла ошибка при генерации: {str(e)}", None


# ---------------------------------------------------------
# ПРОФЕССИОНАЛЬНЫЙ ИНТЕРФЕЙС GRADIO (БЕЗ ИЗЛИШЕСТВ)
# ---------------------------------------------------------
with gr.Blocks(title="3D Asset Generator", theme=gr.themes.Soft(primary_hue="zinc", neutral_hue="slate")) as demo:
    gr.Markdown("## Onyx 3D Asset Generator")
    gr.Markdown("Генерация PBR-моделей. Оптимизировано для локального использования.")
    
    with gr.Row():
        with gr.Column(scale=4):
            gr.Markdown("#### Исходное изображение")
            input_image = gr.Image(type="pil", label="Текстура (PNG/JPG)", height=350)
            
            gr.Markdown("#### Настройки геометрии")
            target_poly = gr.Slider(
                minimum=100, maximum=20000, step=100, value=2000, 
                label="Целевой полигонаж (Triangles)"
            )
            remesh_alg = gr.Radio(
                choices=["quad", "triangle", "none"], 
                value="quad", 
                label="Алгоритм сетки (Топология)"
            )
            
            gr.Markdown("#### Дополнительные параметры")
            with gr.Row():
                remove_bg = gr.Checkbox(label="Удалять фон (rembg)", value=True)
                estimate_illumination = gr.Checkbox(label="Делайтинг (удаление теней)", value=False)
            with gr.Row():
                flat_shading = gr.Checkbox(label="Плоский шейдинг (Flat)", value=False)
                export_textures = gr.Checkbox(label="Экспортировать PBR-текстуры отдельно", value=False)
            
            gr.Markdown("#### Экспорт и Текстуры")
            with gr.Row():
                output_format = gr.Radio(choices=["GLB", "OBJ", "FBX"], value="FBX", label="Формат")
                tex_res = gr.Radio(choices=["1024", "2048", "4096"], value="2048", label="Разрешение текстуры")
                
            generate_btn = gr.Button("Запустить генерацию", variant="primary")
            
        with gr.Column(scale=6):
            gr.Markdown("#### Готовый 3D Ассет")
            output_3d = gr.Model3D(label="Превью (GLB/OBJ)", height=500)
            
            gr.Markdown("#### Лог консоли")
            output_status = gr.Textbox(label="Статус", lines=2, interactive=False, max_lines=4)

    generate_btn.click(
        fn=generate_3d_model,
        inputs=[
            input_image, 
            target_poly, 
            output_format, 
            tex_res, 
            remesh_alg,
            estimate_illumination,
            remove_bg,
            flat_shading,
            export_textures
        ],
        outputs=[output_status, output_3d]
    )

if __name__ == "__main__":
    print("Запуск интерфейса...")
    demo.launch(server_name="127.0.0.1", server_port=7862, inbrowser=True)
