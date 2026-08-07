import os
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import dashscope
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS


def application_root() -> Path:
    """Return the resource directory for source and PyInstaller builds."""
    bundled_root = getattr(sys, "_MEIPASS", None)
    return Path(bundled_root) if bundled_root else Path(__file__).resolve().parent


ROOT_DIR = application_root()
STATIC_DIR = ROOT_DIR / "static"
IMAGE_DIR = ROOT_DIR / "images"
MODEL_NAME = "qwen-turbo"
PREDICTION_YEAR = 2026


@dataclass(frozen=True)
class PredictionInput:
    flower: Any
    location: Any
    month: Any
    temperature: Any
    sunshine_hours: Any

    @classmethod
    def from_json(cls, values: Mapping[str, Any]) -> "PredictionInput":
        return cls(
            flower=values.get("flower"),
            location=values.get("location"),
            month=values.get("month"),
            temperature=values.get("temp"),
            sunshine_hours=values.get("sun"),
        )


def prediction_prompt(item: PredictionInput) -> str:
    return f"""
你是一个中国花期预测专家，请结合常识、气候带、历史经验，给出一个合理的花期范围（允许误差）。

输入：
花卉：{item.flower}
地点：{item.location}
计划月份：{PREDICTION_YEAR}年{item.month}月
平均温度{item.temperature}摄氏度
平均日照时间{item.sunshine_hours}小时

请考虑：
- 联网搜索该月份的气象预测数据
- 中国南北气候差异
- 温度、降水的影响
- 常见开花时间规律

输出格式：
花期：xx月xx日 - xx月xx日
推荐景点：xx、xx

输出要求：
1.不要使用Markdown格式，所有输出都是正文，仅以缩进、换行
2.第一行输出花期，第二行输出推荐的游玩地点，列举景点名字即可
3.第三行给出交通建议，比如到达哪个动车站或到达哪个机场
4.如果用户计划的旅游季节、地点，真的很反时节，比如夏天在南方看腊梅是不合理的事情，那么请你给出“季节不合适，推荐变更赏花计划”等劝谏，简短温和
"""


def ask_model(item: PredictionInput) -> str:
    response = dashscope.Generation.call(
        model=MODEL_NAME,
        prompt=prediction_prompt(item),
    )
    output = getattr(response, "output", None)
    text = getattr(output, "text", None)
    if text is None:
        raise RuntimeError("模型没有返回可用的预测文本")
    return text


app = Flask(__name__, static_folder=str(STATIC_DIR))
CORS(app)
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")


@app.route("/")
def login_page():
    return send_from_directory(STATIC_DIR, "login.html")


@app.route("/index.html")
def index_page():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/image/<path:filename>")
def get_image(filename: str):
    return send_from_directory(IMAGE_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    prediction_input = PredictionInput.from_json(payload)
    return jsonify(result=ask_model(prediction_input))


def open_browser() -> None:
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:5000")


def run_local_server() -> None:
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    run_local_server()
