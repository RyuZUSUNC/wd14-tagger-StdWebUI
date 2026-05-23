import gradio as gr
from pathlib import Path
import webbrowser
import threading
from PIL import Image

from tagger.interrogators import interrogators
from tagger.interrogator.interrogator import AbsInterrogator


# =========================
# 读取排除词
# =========================
def load_exclude_tags():
    exclude_tags = set()

    exclude_file = Path("exclude.txt")

    if exclude_file.exists():
        with open(exclude_file, "r", encoding="utf-8") as f:
            for line in f:
                tag = line.strip()

                if not tag:
                    continue

                if tag.startswith("#"):
                    continue

                # 支持空格格式，自动转下划线
                normalized_tag = tag.replace(" ", "_")

                exclude_tags.add(normalized_tag)

    return exclude_tags


# =========================
# 后处理
# =========================
def process_tags(tags_dict, threshold, exclude_tags=None):

    if exclude_tags is None:
        exclude_tags = set()

    raw_tags = {
        k: v
        for k, v in tags_dict.items()
        if v >= threshold
    }

    excluded_tags = []

    filtered_tags = {}

    for tag, value in raw_tags.items():

        if tag in exclude_tags:
            excluded_tags.append(tag.replace("_", " "))
            continue

        filtered_tags[tag] = value

    tags = AbsInterrogator.postprocess_tags(
        filtered_tags,
        threshold=threshold,
        escape_tag=False,
        replace_underscore=False,
        exclude_tags=set(),
        additional_tags=[]
    )

    # 替换下划线为空格
    formatted_tags = [
        tag.replace("_", " ")
        for tag in tags.keys()
    ]

    return formatted_tags, excluded_tags


# =========================
# 单图反推
# =========================
def predict_image(
    image,
    model_name,
    threshold,
    use_cpu,
    disable_exclude
):

    if image is None:
        return "No image"

    interrogator = interrogators[model_name]

    if use_cpu:
        interrogator.use_cpu()

    pil_image = Image.fromarray(image)

    result = interrogator.interrogate(pil_image)

    ratings = result[0]
    tags = result[1]

    exclude_tags = None if disable_exclude else load_exclude_tags()

    processed_tags, excluded_tags = process_tags(
        tags,
        threshold,
        exclude_tags
    )

    tags_text = ", ".join(processed_tags)

    excluded_text = ", ".join(excluded_tags)

    rating_text = "\n".join([
        f"{k}: {v:.4f}"
        for k, v in ratings.items()
    ])

    return rating_text, tags_text, excluded_text


# =========================
# 批量反推
# =========================
def batch_predict(
    folder,
    model_name,
    threshold,
    overwrite,
    use_cpu,
    disable_exclude
):

    if not folder:
        return "No folder"

    folder_path = Path(folder)

    if not folder_path.exists():
        return "Folder not found"

    interrogator = interrogators[model_name]

    if use_cpu:
        interrogator.use_cpu()

    exclude_tags = None if disable_exclude else load_exclude_tags()

    image_exts = [".png", ".jpg", ".jpeg", ".webp"]

    count = 0

    for image_path in folder_path.iterdir():

        if image_path.suffix.lower() not in image_exts:
            continue

        txt_path = image_path.with_suffix(".txt")

        if txt_path.exists() and not overwrite:
            continue

        try:
            image = Image.open(image_path)

            result = interrogator.interrogate(image)

            tags = result[1]

            processed_tags, excluded_tags = process_tags(
                tags,
                threshold,
                exclude_tags
            )

            tags_text = ", ".join(processed_tags)

            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(tags_text)

            count += 1

        except Exception as e:
            print(e)

    return f"Done. Processed {count} images"


# =========================
# 保存排除词
# =========================
def save_exclude_tags(text):

    with open("exclude.txt", "w", encoding="utf-8") as f:
        f.write(text)

    return "Saved exclude.txt"


# =========================
# 读取排除词文本
# =========================
def load_exclude_text():

    exclude_file = Path("exclude.txt")

    if not exclude_file.exists():
        return ""

    with open(exclude_file, "r", encoding="utf-8") as f:
        return f.read()


# =========================
# UI
# =========================
with gr.Blocks(
    title="WD14 Tagger WebUI",
    css="""
    #tags_output textarea {
        font-size: 18px !important;
        line-height: 1.5 !important;
    }

    #excluded_output textarea {
        font-size: 16px !important;
        line-height: 1.5 !important;
    }
    """
) as demo:

    gr.Markdown("# WD14 Tagger WebUI")

    with gr.Tab("Single Image"):

        with gr.Row():

            input_image = gr.Image(
                type="numpy",
                height=300,
                width=500,
                image_mode="RGB",
                container=True
            )

            with gr.Column():

                model_dropdown = gr.Dropdown(
                    choices=list(interrogators.keys()),
                    value="wd-eva02-large-tagger-v3",
                    label="Model"
                )

                threshold_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.35,
                    step=0.01,
                    label="Threshold"
                )

                cpu_checkbox = gr.Checkbox(
                    value=False,
                    label="Use CPU"
                )

                disable_exclude_checkbox = gr.Checkbox(
                    value=False,
                    label="Disable Exclude Tags"
                )

                predict_button = gr.Button("Predict")

        rating_output = gr.Textbox(
            label="Ratings",
            lines=4
        )

        tags_output = gr.Textbox(
            label="Tags",
            lines=8,
            elem_id="tags_output"
        )

        excluded_output = gr.Textbox(
            label="Excluded Tags",
            lines=4,
            elem_id="excluded_output"
        )

        predict_button.click(
            fn=predict_image,
            inputs=[
                input_image,
                model_dropdown,
                threshold_slider,
                cpu_checkbox,
                disable_exclude_checkbox
            ],
            outputs=[
                rating_output,
                tags_output,
                excluded_output
            ]
        )

    with gr.Tab("Exclude Tags"):

        exclude_textbox = gr.Textbox(
            label="exclude.txt",
            lines=20,
            value=load_exclude_text()
        )

        with gr.Row():

            reload_exclude_button = gr.Button("Reload")

            save_exclude_button = gr.Button("Save")

        exclude_status = gr.Textbox(
            label="Status"
        )

        reload_exclude_button.click(
            fn=load_exclude_text,
            outputs=exclude_textbox
        )

        save_exclude_button.click(
            fn=save_exclude_tags,
            inputs=exclude_textbox,
            outputs=exclude_status
        )

    with gr.Tab("Batch"):

        folder_input = gr.Textbox(
            label="Folder Path",
            placeholder=r"F:\images"
        )

        batch_model_dropdown = gr.Dropdown(
            choices=list(interrogators.keys()),
            value="wd-eva02-large-tagger-v3",
            label="Model"
        )

        batch_threshold_slider = gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.35,
            step=0.01,
            label="Threshold"
        )

        overwrite_checkbox = gr.Checkbox(
            value=False,
            label="Overwrite txt"
        )

        batch_cpu_checkbox = gr.Checkbox(
            value=False,
            label="Use CPU"
        )

        batch_disable_exclude_checkbox = gr.Checkbox(
            value=False,
            label="Disable Exclude Tags"
        )

        batch_button = gr.Button("Start Batch")

        batch_output = gr.Textbox(
            label="Result"
        )

        batch_button.click(
            fn=batch_predict,
            inputs=[
                folder_input,
                batch_model_dropdown,
                batch_threshold_slider,
                overwrite_checkbox,
                batch_cpu_checkbox,
                batch_disable_exclude_checkbox
            ],
            outputs=batch_output
        )


# =========================
# 自动打开浏览器
# =========================
def open_browser():
    webbrowser.open("http://127.0.0.1:7860")


threading.Timer(1.5, open_browser).start()


demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    inbrowser=False
)