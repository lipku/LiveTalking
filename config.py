###############################################################################
#  Config Parsing — CLI Arguments + YAML Configuration
###############################################################################

import argparse
import json
import os

try:
    import yaml
    _has_yaml = True
except ImportError:
    _has_yaml = False


def str_or_int(value):
    """Try converting to int; return str on failure"""
    try:
        return int(value)
    except ValueError:
        return value


def _yaml_to_args(yaml_cfg):
    """Convert YAML dictionary keys to argparse-compatible `--key` format.

    Default argparse dest rules: `--model` -> `model`, `--push-url` -> `push_url`.
    This function supports both key styles:
      - model / batch_size          -> passed through directly
      - model-name / batch-size    -> converted to model_name / batch_size
    """
    result = {}
    for k, v in yaml_cfg.items():
        dest = k.replace('-', '_')
        result[dest] = v
    return result


def parse_args():
    """Parse command-line arguments with YAML config file overriding defaults.

    Priority: CLI arguments > YAML config file > add_argument(default=...)
    """
    parser = argparse.ArgumentParser(description="LiveTalking Digital Human Server")

    # ─── Config File ───────────────────────────────────────────────────
    parser.add_argument('--config', '-c', type=str, default='config.yaml',
                        help='YAML config file path (set to empty string to skip)')

    # ─── Audio ─────────────────────────────────────────────────────────
    parser.add_argument('--fps', type=int, default=25, help="video fps, must be 25")
    parser.add_argument('-l', type=int, default=10)
    parser.add_argument('-m', type=int, default=8)
    parser.add_argument('-r', type=int, default=10)

    # ─── Video / Frame ─────────────────────────────────────────────────
    # parser.add_argument('--W', type=int, default=450, help="GUI width")
    # parser.add_argument('--H', type=int, default=450, help="GUI height")

    # ─── Digital Human Model ───────────────────────────────────────────
    parser.add_argument('--model', type=str, default='wav2lip',
                        help="avatar model: musetalk/wav2lip/ultralight")
    parser.add_argument('--avatar_id', type=str, default='wav2lip256_avatar1',
                        help="avatar id in data/avatars")
    parser.add_argument('--batch_size', type=int, default=16, help="infer batch")
    parser.add_argument('--modelres', type=int, default=192)
    parser.add_argument('--modelfile', type=str, default='')

    # ─── Custom Actions & Multi-Avatar ─────────────────────────────────
    parser.add_argument('--customvideo_config', type=str, default='',
                        help="custom action json")

    # ─── TTS ───────────────────────────────────────────────────────────
    parser.add_argument('--tts', type=str, default='vieneutts',
                        help="tts plugin: vieneutts/pipertts/edgetts/gpt-sovits/cosyvoice/fishtts/tencent/doubao/indextts2/azuretts/qwentts")
    parser.add_argument('--REF_FILE', type=str, default="Hải Đăng",
                        help="VieNeu voice name / reference audio path (wav/mp3) / Piper .onnx path")
    parser.add_argument('--REF_TEXT', type=str, default=None)
    parser.add_argument('--TTS_SERVER', type=str, default='http://127.0.0.1:8020')

    # ─── LLM ──────────────────────────────────────────────────────────
    parser.add_argument('--llm_provider', type=str, default='dashscope',
                        help="llm provider: dashscope/orcarouter/ollama")
    parser.add_argument('--llm_model', type=str, default='',
                        help="llm model override, empty = provider default (qwen-plus / orcarouter/auto / qwen2.5:3b)")

    # ─── Transport ─────────────────────────────────────────────────────
    parser.add_argument('--transport', type=str, default='webrtc',
                        help="output: rtcpush/webrtc/rtmp/virtualcam")
    parser.add_argument('--stun', type=str, default='stun:stun.freeswitch.org:3478',
                        help="stun server url")
    parser.add_argument('--push_url', type=str,
                        default='http://localhost:1985/rtc/v1/whip/?app=live&stream=livestream')
    parser.add_argument('--max_session', type=int, default=5)
    parser.add_argument('--listenport', type=int, default=8010,
                        help="web listen port")

    # ─── Virtual Camera ────────────────────────────────────────────────
    parser.add_argument('--audio_output_device', type=int, default=None,
                        help="Audio output device index (None=system default, only for --transport=virtualcam). Run python list_audio_devices.py to list all devices")

    # ─── Load YAML Config File ─────────────────────────────────────────
    if _has_yaml:
        # Run a preliminary parse with known args only to extract --config
        tmp_opt, _ = parser.parse_known_args()
        config_path = tmp_opt.config
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                yaml_cfg = yaml.safe_load(f)
            if yaml_cfg and isinstance(yaml_cfg, dict):
                yaml_defaults = _yaml_to_args(yaml_cfg)
                parser.set_defaults(**yaml_defaults)
    else:
        print("[config] PyYAML is not installed, skipping YAML config loading. "
              "Install: pip install pyyaml")

    # ─── Parse CLI Arguments ───────────────────────────────────────────
    opt = parser.parse_args()

    # ─── Post-processing ───────────────────────────────────────────────
    opt.customopt = []
    if opt.customvideo_config:
        with open(opt.customvideo_config, 'r') as f:
            opt.customopt = json.load(f)

    return opt
