"""
Generate a 3.5-minute 1280x720 30fps H.264/AAC MP4 demonstration video
covering sensing pipeline, Wokwi ESP32 architecture, live telemetry output,
PTQ vs QAT quantization, and Pareto frontier evaluation.
"""

import asyncio
import subprocess
from pathlib import Path
import edge_tts
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "video"
ASSETS_DIR = ROOT / "report" / "assets"
OUTPUT_MP4 = ROOT / "demo.mp4"

VOICE = "en-US-AndrewNeural"

SLIDES = [
    {
        "id": "01_intro",
        "title": "On-Device Environmental Anomaly Detection on ESP32",
        "subtitle": "AIoT Course Project | Satvik Singh",
        "narration": (
            "Hello! In this demonstration, I present my AIoT course project: an on-device "
            "environmental anomaly detection prototype built for the ESP32 microcontroller in Wokwi. "
            "The goal is to detect equipment overheating and hazardous gas leaks locally at the edge, "
            "instead of streaming raw sensor telemetry continuously to the cloud. "
            "By running a quantized neural network directly on the ESP32, the node reduces wireless "
            "bandwidth, saves battery energy, and continues local visual alerting even when the network drops."
        ),
        "bullets": [
            "Target Platform: ESP32 DevKitC v4 (Wokwi simulation)",
            "Sensors: DHT22 (temperature and humidity) + MQ2 (analog gas/smoke)",
            "On-Device Classifier: 3-class MLP (Normal, Thermal Drift, Gas Hazard)",
            "Optimization: Quantization-Aware Training (Float32 -> Int8 fixed-point)",
            "Communication: Event-driven MQTT JSON alerts + duty-cycled sleep",
        ],
    },
    {
        "id": "02_hardware",
        "title": "Hardware Architecture and Sensing Interface",
        "subtitle": "Digital 1-Wire (DHT22) + 12-Bit Analog ADC (MQ2) + Local GPIO",
        "narration": (
            "Let us look at the hardware and sensing setup in diagram dot json. "
            "The ESP32 connects to a DHT22 sensor on GPIO 15 using a digital single-wire interface, "
            "and an MQ2 gas sensor connected to GPIO 34, which is a 12-bit analog-to-digital converter pin. "
            "Because analog MQ2 readings can suffer from electrical and quantization noise, "
            "the firmware takes three consecutive ADC samples 5 milliseconds apart and averages them. "
            "A green status LED on GPIO 4 indicates normal conditions, a red alert LED on GPIO 2 flags anomalies, "
            "and a pushbutton on GPIO 14 injects a controlled gas stress test during simulation."
        ),
        "diagram": True,
    },
    {
        "id": "03_pipeline",
        "title": "Sensing Pipeline, Synchronization, and Duty Cycling",
        "subtitle": "0.5 Hz Polling | W=5 Ring Buffer | Zero-Order Hold | MQTT Pub-Sub",
        "narration": (
            "For the reading model, the firmware uses active polling every 2 seconds, or 0.5 Hertz. "
            "This matches the DHT22 minimum sampling interval and easily captures slow indoor thermal drift "
            "and gas diffusion according to the Nyquist principle, without wasting power. "
            "A five-sample circular ring buffer synchronizes temperature, humidity, and gas readings onto "
            "a common timeline. If a DHT22 frame returns NaN, a zero-order hold reuses the last valid value. "
            "For communication, MQTT publish-subscribe telemetry transmits only compressed alerts on topic "
            "aiot slash env slash node1 slash alerts, or a periodic heartbeat every five cycles, before entering "
            "timer-driven light sleep for 10 seconds to conserve energy."
        ),
        "image": "sensor_trace.png",
    },
    {
        "id": "04_demo_serial",
        "title": "End-to-End ESP32 Execution and MQTT Output",
        "subtitle": "Live Wokwi Serial Monitor Trace (Normal -> Thermal Drift -> Gas Hazard)",
        "narration": (
            "Here is the live execution trace from the ESP32 firmware in sketch dot ino. "
            "At startup, the node initializes a 15-second hardware watchdog timer and fills its five-sample window. "
            "During normal conditions around 23 degrees Celsius and 145 ppm gas, the green LED stays lit "
            "and the node publishes a heartbeat to the telemetry topic. "
            "When temperature climbs toward 36 degrees with falling humidity, the model immediately classifies "
            "Thermal Drift in 52 microseconds and turns on the red alert LED. "
            "When the MQ2 gas level spikes above 480 ppm, it switches to Gas Hazard and publishes an immediate "
            "alert payload, followed by entering low-power light sleep after the active burst."
        ),
        "terminal": [
            "AIoT Environmental Anomaly Node Initialized (Int8 QAT)",
            "{\"topic\":\"aiot/env/node1/telemetry\",\"state\":\"Normal\",\"temp_c\":23.40,\"humidity_pct\":46.10,\"gas_ppm\":145.2,\"latency_us\":52}",
            "{\"topic\":\"aiot/env/node1/alerts\",\"state\":\"Thermal Drift\",\"temp_c\":36.20,\"humidity_pct\":31.80,\"gas_ppm\":152.0,\"latency_us\":52}",
            "{\"topic\":\"aiot/env/node1/alerts\",\"state\":\"Gas Hazard\",\"temp_c\":25.80,\"humidity_pct\":44.50,\"gas_ppm\":512.4,\"latency_us\":52}",
            "[DUTY_CYCLE] Entering low-power sleep window...",
        ],
    },
    {
        "id": "05_quantization",
        "title": "On-Device AI Model and Int8 Quantization",
        "subtitle": "9 -> 24 -> 12 -> 3 MLP | Group-Aware Validation | PTQ vs. QAT",
        "narration": (
            "Now let us examine the machine learning model and edge optimization. "
            "The classifier is a compact 9 to 24 to 12 to 3 Multi-Layer Perceptron with 579 parameters. "
            "To prevent temporal data leakage across sliding windows, I used a group-aware split across "
            "eight independent room sessions: six sessions for training and two unseen rooms for testing. "
            "I compared a Float32 baseline against Post-Training Quantization and Quantization-Aware Training. "
            "With symmetric per-tensor Int8 weights, Int32 biases, and Q16 fixed-point activation scaling, "
            "PTQ slightly lowered accuracy from 95.40 percent to 95.24 percent due to rounding noise. "
            "Fine-tuning with QAT using a Straight-Through Estimator compensated for reduced precision and actually "
            "improved unseen room accuracy to 96.67 percent."
        ),
        "bullets": [
            "Features (9): temp, humidity, gas, 5-step deltas, rolling means, interaction",
            "Validation: GroupShuffleSplit (1,890 train windows / 630 unseen test windows)",
            "Float32 Baseline: 32-bit floats, 2,316 bytes, ~185 us ESP32 latency",
            "PTQ Int8: Symmetric int8 weights [-127, 127], 696 bytes, slight rounding drop",
            "QAT Int8: 90 epochs STE fine-tuning + Q16 fixed-point scales, 96.67% accuracy",
        ],
    },
    {
        "id": "06_pareto",
        "title": "Pareto Frontier: Accuracy, Latency, and Memory",
        "subtitle": "3.33x Smaller Footprint and 3.56x Faster Inference on ESP32",
        "narration": (
            "Looking at the Pareto frontier plots and confusion matrix, we see a clear edge win. "
            "Moving from Float32 to QAT Int8 cuts parameter memory by 69.9 percent, from 2,316 bytes down "
            "to just 696 bytes, and reduces estimated ESP32 inference latency from 185 microseconds to 52 microseconds. "
            "Because QAT Int8 achieves both higher accuracy at 96.67 percent and lower memory and latency, "
            "it dominates the Pareto frontier with zero accuracy-size trade-off penalty."
        ),
        "dual_images": ["pareto_frontier.png", "confusion_matrix.png"],
    },
    {
        "id": "07_conclusion",
        "title": "Reproducibility and Summary",
        "subtitle": "Full Source, Metrics, and Verification Pipeline on GitHub",
        "narration": (
            "Finally, all experiments and numbers are 100 percent reproducible from the GitHub repository. "
            "Running run_pipeline dot py regenerates the dataset, trains Float32, PTQ, and QAT models, "
            "creates all plots, and exports model_int8 dot h. "
            "Running verify_firmware_math dot py confirms that the C integer Q16 parameters in the header "
            "match the exact 96.67 percent test accuracy on unseen rooms. Thank you for watching!"
        ),
        "bullets": [
            "1. python scripts/run_pipeline.py  -> trains models, plots, exports headers",
            "2. python scripts/verify_firmware_math.py  -> verifies 96.67% Q16 parity",
            "3. firmware/sketch.ino + diagram.json  -> Wokwi ESP32 simulation",
            "Result: Reliable, low-power, Pareto-optimal environmental anomaly detection",
        ],
    },
]


def load_font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_wrapped(draw, text, xy, font, fill, max_width, line_height):
    x, y = xy
    words = text.split()
    line = ""
    for w in words:
        test = f"{line} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            line = test
        else:
            draw.text((x, y), line, font=font, fill=fill)
            y += line_height
            line = w
    if line:
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height
    return y


def render_slide(slide: dict, out_path: Path):
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), "#f8fafc")
    draw = ImageDraw.Draw(img)

    font_title = load_font(34, bold=True)
    font_sub = load_font(20, bold=False)
    font_body = load_font(22, bold=False)
    font_code = load_font(16, bold=False)

    # Top header bar
    draw.rectangle([0, 0, W, 118], fill="#0f172a")
    draw.rectangle([0, 118, W, 124], fill="#2563eb")
    draw.text((52, 22), slide["title"], font=font_title, fill="#ffffff")
    draw.text((52, 72), slide["subtitle"], font=font_sub, fill="#93c5fd")

    y = 160

    if "bullets" in slide:
        for b in slide["bullets"]:
            draw.ellipse([56, y + 10, 68, y + 22], fill="#2563eb")
            y = draw_wrapped(draw, b, (86, y), font_body, "#1e293b", 1120, 34)
            y += 18

    if slide.get("diagram"):
        # Draw clean schematic blocks
        draw.rounded_rectangle([80, 175, 430, 560], radius=12, fill="#e0f2fe", outline="#0284c7", width=3)
        draw.text((130, 195), "Sensors & Inputs", font=load_font(24, True), fill="#0369a1")
        draw.rounded_rectangle([110, 250, 400, 330], radius=8, fill="#ffffff", outline="#0284c7", width=2)
        draw.text((130, 265), "DHT22 (GPIO 15)\nDigital Temp + Humidity", font=load_font(18, False), fill="#0f172a")
        draw.rounded_rectangle([110, 355, 400, 435], radius=8, fill="#ffffff", outline="#d97706", width=2)
        draw.text((130, 370), "MQ2 Gas (GPIO 34 ADC)\n3-Sample Avg Filter", font=load_font(18, False), fill="#0f172a")
        draw.rounded_rectangle([110, 460, 400, 530], radius=8, fill="#ffffff", outline="#4f46e5", width=2)
        draw.text((130, 475), "Button (GPIO 14)\nStress Test Trigger", font=load_font(18, False), fill="#0f172a")

        draw.rounded_rectangle([490, 210, 820, 530], radius=12, fill="#eef2ff", outline="#1d4ed8", width=3)
        draw.text((545, 235), "ESP32 DevKitC v4", font=load_font(25, True), fill="#1e3a8a")
        draw.text((520, 295), "- 0.5 Hz Polling Loop\n- W=5 Ring Buffer\n- Zero-Order Hold (NaN)\n- QAT Int8 MLP (696 B)\n- 52 us On-Device Inference\n- 15s Hardware Watchdog", font=load_font(19, False), fill="#1e293b")

        draw.rounded_rectangle([880, 175, 1200, 560], radius=12, fill="#ecfdf5", outline="#16a34a", width=3)
        draw.text((935, 195), "Outputs & Cloud", font=load_font(24, True), fill="#15803d")
        draw.rounded_rectangle([910, 255, 1170, 345], radius=8, fill="#ffffff", outline="#dc2626", width=2)
        draw.text((930, 272), "Red / Green LEDs\n(GPIO 2 / GPIO 4)", font=load_font(18, False), fill="#0f172a")
        draw.rounded_rectangle([910, 375, 1170, 495], radius=8, fill="#ffffff", outline="#16a34a", width=2)
        draw.text((930, 392), "MQTT JSON Alerts\naiot/env/node1/alerts\n+ Light Sleep Duty Cycle", font=load_font(18, False), fill="#0f172a")

        # Arrows
        draw.line([430, 365, 490, 365], fill="#1e293b", width=4)
        draw.line([820, 365, 880, 365], fill="#1e293b", width=4)

    if "image" in slide:
        pic = Image.open(ASSETS_DIR / slide["image"]).convert("RGB")
        pic.thumbnail((1160, 540))
        px = (W - pic.width) // 2
        img.paste(pic, (px, 150))

    if "dual_images" in slide:
        p1 = Image.open(ASSETS_DIR / slide["dual_images"][0]).convert("RGB")
        p2 = Image.open(ASSETS_DIR / slide["dual_images"][1]).convert("RGB")
        p1.thumbnail((730, 500))
        p2.thumbnail((430, 460))
        img.paste(p1, (45, 175))
        img.paste(p2, (805, 185))

    if "terminal" in slide:
        draw.rounded_rectangle([52, 160, 1228, 650], radius=12, fill="#0b1120", outline="#334155", width=2)
        draw.text((76, 178), "Wokwi ESP32 Serial Monitor @ 115200 baud", font=load_font(18, True), fill="#38bdf8")
        ty = 230
        for line in slide["terminal"]:
            color = "#4ade80" if "Normal" in line or "Initialized" in line else "#f87171" if "alerts" in line else "#fbbf24"
            ty = draw_wrapped(draw, f"> {line}", (76, ty), font_code, color, 1120, 26)
            ty += 16

    draw.text((52, 682), "Developing the Artificial Intelligence of Things (2026 - 2027) | Course Project Demo", font=load_font(15, False), fill="#64748b")
    img.save(out_path)


async def generate_audio(text: str, out_mp3: Path):
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(str(out_mp3))


def get_duration(media_path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)
    ]).decode().strip()
    return float(out)


async def main():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    segment_files = []
    total_dur = 0.0

    for slide in SLIDES:
        sid = slide["id"]
        png_path = BUILD_DIR / f"{sid}.png"
        mp3_path = BUILD_DIR / f"{sid}.mp3"
        seg_path = BUILD_DIR / f"{sid}.mp4"

        render_slide(slide, png_path)
        await generate_audio(slide["narration"], mp3_path)
        dur = get_duration(mp3_path) + 0.6
        total_dur += dur

        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(png_path),
            "-i", str(mp3_path),
            "-c:v", "libx264", "-tune", "stillimage", "-r", "30",
            "-pix_fmt", "yuv420p", "-vf", "scale=1280:720",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            "-t", f"{dur:.2f}", str(seg_path)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        segment_files.append(seg_path)

    concat_list = BUILD_DIR / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in segment_files), encoding="utf-8")

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", str(OUTPUT_MP4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    final_dur = get_duration(OUTPUT_MP4)
    size_mb = OUTPUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Generated {OUTPUT_MP4} | duration={final_dur:.1f}s ({final_dur/60:.2f} min) | size={size_mb:.2f} MB")


if __name__ == "__main__":
    asyncio.run(main())
