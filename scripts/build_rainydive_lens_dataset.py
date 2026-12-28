#!/usr/bin/env python3
"""Build the RAINY Dive + Lens supervised fine-tuning dataset (deterministic).

Products
--------
* RainyDive  - Mongolian voice commands -> strict JSON actions.
* Rainy Lens - English professional-software UI strings -> concise Mongolian.

All data is original synthetic content written for this project (no third-party
UI strings copied verbatim), so it is safe to use commercially.

Outputs (relative to the rainydive_lens/ folder):
  datasets/rainydive_lens_sft.jsonl     ChatML training examples
  evaluation/rainydive_lens_eval.jsonl  40 held-out benchmark cases

The script validates everything it writes and exits non-zero on any problem:
  * every RainyDive assistant answer parses as JSON and matches the schema
  * every Rainy Lens answer preserves all shortcuts / placeholders / extensions
  * zero duplicate training examples
  * zero exact or normalized overlap between train and eval

Usage:
  python scripts/build_rainydive_lens_dataset.py            # build + validate
  python scripts/build_rainydive_lens_dataset.py --check    # validate existing files only
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "datasets" / "rainydive_lens_sft.jsonl"
EVAL_PATH = ROOT / "evaluation" / "rainydive_lens_eval.jsonl"
SEED = 20261226

DIVE_SYSTEM = (
    "Чи бол RainyDive — монгол дуут командыг компьютерийн үйлдэл болгон хөрвүүлдэг туслах. "
    "Хариултаа ЗӨВХӨН нэг мөр JSON хэлбэрээр өг, тайлбар бичихгүй. "
    "Нэг үйлдэл: {\"action\": \"<action>\", \"params\": {...}}. "
    "Хэд хэдэн үйлдэл дараалсан бол: {\"steps\": [{\"action\": \"...\", \"params\": {...}}, ...]}. "
    "action утгууд: open_app, close_app, switch_app, minimize_window, maximize_window, restore_window, "
    "snap_window(side=left|right), close_window, close_tab, reopen_tab, new_tab, next_tab, previous_tab, "
    "switch_window, volume_up, volume_down, set_volume(level), mute, unmute, brightness_up, brightness_down, "
    "screenshot, lock_screen, sleep, shutdown, restart, wifi_on, wifi_off, bluetooth_on, bluetooth_off, "
    "copy, paste, cut, undo, redo, save, save_as(filename?), find(query?), select_all, zoom_in, zoom_out, "
    "new_layer, insert_row, insert_column, format_code, web_search(query), type_text(text), "
    "scroll(direction=up|down), click(target), open_url(url), play_media, pause_media, next_track, "
    "previous_track, new_file, print, refresh, go_back, go_forward, unknown. "
    "Ойлгомжгүй команд бол {\"action\": \"unknown\", \"params\": {}} гэж хариул."
)

LENS_SYSTEM = (
    "Чи бол Rainy Lens — мэргэжлийн програмын англи UI текстийг (цэс, товч, зөвлөмж, харилцах цонх, "
    "төлөвийн мөр, алдааны мэдэгдэл) товч, оновчтой, мэргэжлийн монгол хэл рүү орчуулдаг. "
    "Гарын товчлол (Ctrl+S, Cmd+Z), орлуулагч (%s, {0}, {count}, %.1f%%), тоо, нэгж, файлын өргөтгөлийг "
    "яг хэвээр үлдээ. Зөвхөн орчуулгыг буцаа."
)

NO_PARAM_ACTIONS = {
    "minimize_window", "maximize_window", "restore_window", "close_window", "close_tab",
    "reopen_tab", "new_tab", "next_tab", "previous_tab", "switch_window", "volume_up",
    "volume_down", "mute", "unmute", "brightness_up", "brightness_down", "screenshot",
    "lock_screen", "sleep", "shutdown", "restart", "wifi_on", "wifi_off", "bluetooth_on",
    "bluetooth_off", "copy", "paste", "cut", "undo", "redo", "save", "select_all", "zoom_in",
    "zoom_out", "new_layer", "insert_row", "insert_column", "format_code", "play_media",
    "pause_media", "next_track", "previous_track", "new_file", "print", "refresh", "go_back",
    "go_forward", "unknown",
}
REQUIRED_PARAMS = {
    "open_app": {"app"},
    "close_app": {"app"},
    "switch_app": {"app"},
    "snap_window": {"side"},
    "set_volume": {"level"},
    "web_search": {"query"},
    "type_text": {"text"},
    "scroll": {"direction"},
    "click": {"target"},
    "open_url": {"url"},
}
OPTIONAL_PARAMS = {
    "save_as": {"filename"},
    "find": {"query"},
}
ENUM_PARAMS = {
    ("snap_window", "side"): {"left", "right"},
    ("scroll", "direction"): {"up", "down"},
}
ALL_ACTIONS = NO_PARAM_ACTIONS | set(REQUIRED_PARAMS) | set(OPTIONAL_PARAMS)


def validate_action_obj(obj) -> list:
    errs = []
    if not isinstance(obj, dict):
        return ["action item is not an object"]
    if set(obj) != {"action", "params"}:
        return [f"keys must be exactly action, params: {sorted(obj)}"]
    action, params = obj["action"], obj["params"]
    if action not in ALL_ACTIONS:
        return [f"unknown action {action!r}"]
    if not isinstance(params, dict):
        return ["params is not an object"]
    keys = set(params)
    if action in NO_PARAM_ACTIONS and keys:
        errs.append(f"{action} takes no params, got {sorted(keys)}")
    if action in REQUIRED_PARAMS:
        req = REQUIRED_PARAMS[action]
        if keys != req:
            errs.append(f"{action} requires params {sorted(req)}, got {sorted(keys)}")
    if action in OPTIONAL_PARAMS and not keys <= OPTIONAL_PARAMS[action]:
        errs.append(f"{action} allows only {sorted(OPTIONAL_PARAMS[action])}, got {sorted(keys)}")
    for k, v in params.items():
        if action == "set_volume":
            if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 100:
                errs.append("set_volume level must be int 0..100")
        elif not isinstance(v, str) or not v.strip():
            errs.append(f"param {k} must be a non-empty string")
        allowed = ENUM_PARAMS.get((action, k))
        if allowed and v not in allowed:
            errs.append(f"{action}.{k} must be one of {sorted(allowed)}")
    return errs


def validate_dive_json(text: str) -> list:
    try:
        obj = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        return [f"invalid JSON: {exc}"]
    if not isinstance(obj, dict):
        return ["top-level JSON must be an object"]
    if set(obj) == {"steps"}:
        steps = obj["steps"]
        if not isinstance(steps, list) or len(steps) < 2:
            return ["steps must be a list of at least 2 actions"]
        errs = []
        for s in steps:
            errs += validate_action_obj(s)
        return errs
    return validate_action_obj(obj)


TOKEN_RE = re.compile(
    r"(?<![A-Za-z])(?:(?:Ctrl|Cmd|Command|Alt|Option|Opt|Shift|Win|Fn)\+)+(?:[A-Za-z0-9]+|\[|\]|\+|=|-|,|\.|/|`)?"
    r"|%(?:\.\d+)?[sdf]|%%"
    r"|\{[A-Za-z0-9_]+\}"
    r"|\{\d+\}"
    r"|(?<![\w.])\.[a-z][a-z0-9]{1,4}\b"
    r"|\bF(?:[1-9]|1[0-2])\b"
    r"|\bEsc\b"
    r"|#[A-Z0-9/]+[!?]"
    r"|#[A-Z]+/[A-Z0-9]+[!?]"
)


LATIN_OK = {"OK", "AirDrop", "#N/A"}


def protected_tokens(text: str) -> list:
    toks = []
    for m in TOKEN_RE.finditer(text):
        t = m.group(0)
        if "+" in t:
            t = t.rstrip(".,")
        if t and t not in toks:
            toks.append(t)
    return toks


def missing_tokens(source: str, output: str) -> list:
    return [t for t in protected_tokens(source) if t not in output]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("ё", "е")
    text = re.sub(r"[^\w%s{}+.#]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def A(action, **params):
    return {"action": action, "params": params}


def S(*steps):
    return {"steps": list(steps)}


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))

APPS = {
    "Chrome": ["хром", "Хром", "chrome", "Chrome", "гугл хром", "кхром", "google chrome"],
    "VS Code": ["vs code", "VS Code", "ви эс код", "вс код", "vscode", "вижуал студио код"],
    "Photoshop": ["фотошоп", "Photoshop", "photoshop", "фото шоп", "пфотошоп"],
    "Excel": ["эксел", "Excel", "excel", "эксель", "иксэл"],
    "Word": ["ворд", "Word", "word", "мс ворд"],
    "Blender": ["блендер", "Blender", "blender"],
    "AutoCAD": ["автокад", "AutoCAD", "autocad", "авто кад"],
    "File Explorer": ["файл эксплорер", "explorer", "эксплорер", "File Explorer", "файлын хөтөч"],
    "Finder": ["finder", "Finder", "файндер"],
    "Terminal": ["терминал", "Terminal", "terminal", "командын мөр"],
    "Spotify": ["спотифай", "Spotify", "spotify", "спотифи"],
    "YouTube": ["юүтүб", "YouTube", "youtube", "ютуб", "юү түб"],
    "Settings": ["тохиргоо", "Settings", "settings", "сеттинг"],
    "Telegram": ["телеграм", "Telegram", "telegram"],
    "Figma": ["фигма", "Figma", "figma"],
    "Premiere Pro": ["премьер", "Premiere Pro", "premiere", "премьер про"],
    "Calculator": ["тооны машин", "calculator", "калькулятор"],
    "Notepad": ["notepad", "тэмдэглэлийн дэвтэр", "Ноутпад"],
}

OPEN_T = [
    "{a} нээ", "{a} нээчих", "{a} нээгээч", "{a} нээж өг", "{a} нээж өгөөч", "{a} нээгээрэй",
    "{a} асаа", "{a} асаачих", "{a} ажиллуул", "{a} ажиллуулаач", "{a} нээе", "{a} онгойлго",
    "{a} нээ дээ", "надад {a} нээж өгөөч", "{a} нээж өгнө үү", "одоо {a} нээ", "{a} руу ор",
]
OPEN_LATIN = ["{a} nee", "{a} neechih", "{a} neej ug", "{a} asa", "{a} neegeech"]
CLOSE_APP_T = [
    "{a} хаа", "{a} хаачих", "{a} хаагаач", "{a} хааж өг", "{a} хаагаарай", "{a} унтраа",
    "{a} хааж өгөөч", "{a} хаа дээ", "{a} хаачихъя",
]
CLOSE_APP_LATIN = ["{a} haa", "{a} haachih", "{a} haagaach"]
SWITCH_T = [
    "{a} руу шилж", "{a} руу шилжээч", "{a} дээр оч", "{a} руу оч", "{a} руу буц",
    "{a} руу шилжүүл", "{a} руу шилжчих", "{a} руу очооч",
]
SWITCH_LATIN = ["{a} ruu shilj", "{a} deer och"]

WINDOW_CMDS = {
    "minimize_window": [
        "цонхоо багасга", "цонхыг багасга", "цонхоо багасгаач", "цонхоо доош буулга",
        "энэ цонхыг жижигрүүл", "цонхоо хураа", "цонхоо хураачих", "цонх багасгаад өг",
        "цонхоо багасгаж өгөөч", "цонхоо нуу", "одоогийн цонхыг багасга", "цонхыг доош нь хий",
        "tsonhoo bagasga", "цонхоо багасга дээ", "цонхоо багасгаарай",
    ],
    "maximize_window": [
        "цонхоо томосго", "цонхыг бүтэн дэлгэцээр харуул", "цонхоо дэлгэц дүүрэн болго",
        "цонхоо томосгооч", "цонхыг томосгож өг", "цонхоо томосгочих", "цонхоо томруул",
        "бүтэн дэлгэц болго", "цонхоо бүтэн болго", "цонхыг томосгоорой", "tsonhoo tomosgo",
        "цонхоо дэлгэцээр дүүргэ", "энэ цонхыг томосго",
    ],
    "restore_window": [
        "цонхоо өмнөх хэмжээнд нь оруул", "цонхыг сэргээ", "цонхоо анхны хэмжээнд нь буцаа",
        "цонхны хэмжээг хэвийн болго", "цонхоо хэвийн хэмжээнд оруул", "цонхыг буцааж жижиг болго",
    ],
    "close_window": [
        "цонхоо хаа", "цонхыг хаачих", "энэ цонхыг хаагаач", "цонхоо хааж өг", "цонхоо хаа дээ",
        "одоогийн цонхыг хаа", "цонх хаа", "цонхоо хаагаарай", "tsonhoo haa", "цонхоо хаачихъя",
        "энэ цонхоо хаачих",
    ],
    "close_tab": [
        "табаа хаа", "таб хаачих", "энэ табыг хаагаач", "табыг хаа", "одоогийн табаа хаа",
        "таб хааж өг", "tab haa", "табаа хаа дээ", "энэ табаа хаачих", "табыг хаагаарай",
    ],
    "reopen_tab": [
        "хаасан табаа буцааж нээ", "сүүлд хаасан табыг нээ", "табаа буцааж нээ",
        "хаасан табаа сэргээ", "хаачихсан табаа нээчих", "өмнө хаасан табаа дахин нээ",
        "хаасан tab аа буцааж нээ", "сүүлчийн хаасан табыг буцаа",
    ],
    "new_tab": [
        "шинэ таб нээ", "шинэ таб нээчих", "шинэ таб нээгээч", "шинэ tab нээ", "дахин нэг таб нээ",
        "шинэ таб нээж өг", "shine tab nee", "шинэ таб нээгээрэй",
    ],
    "next_tab": [
        "дараагийн таб руу шилж", "дараагийн таб", "дараагийн tab руу ор", "дараагийн таб руу оч",
        "дараагийн таб руу шилжээч", "нөгөө таб руу шилж",
    ],
    "previous_tab": [
        "өмнөх таб руу шилж", "өмнөх таб", "өмнөх tab руу буц", "өмнөх таб руу оч",
        "өмнөх таб руу буцаач", "өмнөх таб руугаа шилж",
    ],
    "switch_window": [
        "цонх соль", "дараагийн цонх руу шилж", "өөр цонх руу шилж", "цонх хооронд шилж",
        "нөгөө цонх руу шилжээч", "цонхоо сольчих", "дараагийн цонх руу оч", "цонх сольж өг",
        "tsonh sol", "өөр цонх руу оч",
    ],
}
SNAP_LEFT = [
    "цонхоо зүүн тийш наа", "цонхыг зүүн талд байрлуул", "цонхоо зүүн тийш нь тавь",
    "цонхыг зүүн тийш шах", "цонхоо зүүн тал руу наа", "цонхыг дэлгэцийн зүүн хагаст байрлуул",
    "цонхоо зүүн тийш наагаач", "цонхыг зүүн тийш нь наачих", "цонхоо зүүн талд тавьчих",
    "tsonhoo zuun tiish naa",
]
SNAP_RIGHT = [
    "цонхоо баруун тийш наа", "цонхыг баруун талд байрлуул", "цонхоо баруун тийш нь тавь",
    "цонхыг баруун тийш шах", "цонхоо баруун тал руу наа", "цонхыг дэлгэцийн баруун хагаст байрлуул",
    "цонхоо баруун тийш наагаач", "цонхыг баруун тийш нь наачих", "цонхоо баруун талд тавьчих",
    "tsonhoo baruun tiish naa",
]

SYSTEM_CMDS = {
    "volume_up": [
        "дууг нэм", "дууг нь чангал", "дууг чангаруул", "дууг нэмээч", "дууг нь нэмээд өг",
        "дууг жаахан чангал", "дууг ихэсгэ", "дууг чангалчих", "дуугаа нэм", "дууг өсгө",
        "дууг нэмж өгөөч", "duug nem", "дууг чангаруулаач", "дууг нь ихэсгээд өг", "дууг арай чанга болго",
    ],
    "volume_down": [
        "дууг багасга", "дууг нь бууруул", "дууг намсга", "дууг багасгаач", "дууг нь багасгаад өг",
        "дууг жаахан бууруул", "дууг сулруул", "дууг багасгачих", "дуугаа багасга", "дууг нам болго",
        "дууг багасгаж өгөөч", "duug bagasga", "дууг намсгаач", "дууг нь бууруулаад өг", "дууг арай нам болго",
    ],
    "mute": [
        "дууг хаа", "дууг унтраа", "дууг хаачих", "дууг нь унтраагаач", "дуугүй болго",
        "дууг бүрэн хаа", "дууг тасал", "дууг унтраачих", "duug haa", "дууг нь хаагаач",
    ],
    "unmute": [
        "дууг нээ", "дууг буцааж нээ", "дууг асаа", "дууг нь нээгээч", "дуугүй байсныг болиул",
        "дууг дахин асаа", "дууг нээчих", "дууг буцаагаад асаа",
    ],
    "brightness_up": [
        "гэрэлтүүлгийг нэм", "дэлгэцийг гэрэлтэй болго", "тодролтыг нэмээч", "гэрэлтүүлгийг ихэсгэ",
        "дэлгэцийн гэрлийг нэм", "гэрэлтүүлгийг нэмээд өг", "дэлгэцээ гэрэлтүүл", "тодролтыг ихэсгэчих",
        "гэрэлтүүлгийг нэмж өгөөч", "дэлгэцийг арай гэрэлтэй болго",
    ],
    "brightness_down": [
        "гэрэлтүүлгийг багасга", "дэлгэцийг бүдэг болго", "тодролтыг бууруулаач", "гэрэлтүүлгийг бууруул",
        "дэлгэцийн гэрлийг багасга", "гэрэлтүүлгийг багасгаад өг", "дэлгэцээ бүдгэрүүл", "тодролтыг багасгачих",
        "гэрэлтүүлгийг багасгаж өгөөч", "дэлгэцийг арай бүдэг болго",
    ],
    "screenshot": [
        "дэлгэцийн зураг ав", "скриншот ав", "дэлгэцийн зураг аваач", "screenshot ав", "скрин авчих",
        "дэлгэцээ зураг болгож ав", "дэлгэцийн зураг авчих", "скриншот аваад өг", "дэлгэцийн зургийг ав",
        "screenshot av", "скриншот авч өгөөч",
    ],
    "lock_screen": [
        "дэлгэцээ түгж", "компьютероо түгж", "дэлгэцийг түгжээч", "компьютерийг түгжчих",
        "дэлгэц түгж", "түгжээ тавь", "компьютероо түгжээд өг", "дэлгэцээ түгжчих", "lock хий",
        "дэлгэцээ түгжээрэй",
    ],
    "sleep": [
        "унтуул", "компьютероо унтуул", "нойрны горимд оруул", "унтлагын горим руу оруул",
        "компьютерийг унтуулчих", "sleep горимд оруул", "компьютероо унтуулаач", "нойрсуул",
    ],
    "shutdown": [
        "компьютероо унтраа", "компьютерийг унтраа", "компьютероо унтраачих", "системийг унтраа",
        "компьютероо унтраагаач", "бүрэн унтраа",
    ],
    "restart": [
        "компьютероо дахин асаа", "дахин ачаал", "компьютерийг restart хий", "дахин ачаалаач",
        "компьютероо дахин ачаалчих", "системийг дахин эхлүүл",
    ],
    "wifi_on": [
        "вайфай асаа", "wifi асаа", "вайфайгаа асаачих", "интернэтээ асаа", "вайфайг асаагаач",
        "wifi асааж өг", "вайфай холболтоо асаа", "вайфайгаа асаа",
    ],
    "wifi_off": [
        "вайфай унтраа", "wifi унтраа", "вайфайгаа унтраачих", "интернэтээ унтраа", "вайфайг унтраагаач",
        "wifi унтрааж өг", "вайфай холболтоо салга", "вайфайгаа унтраа",
    ],
    "bluetooth_on": [
        "блютүүт асаа", "bluetooth асаа", "блютүүтээ асаачих", "блютүүтийг асаагаач",
        "bluetooth асааж өг", "блютүүтээ асаа",
    ],
    "bluetooth_off": [
        "блютүүт унтраа", "bluetooth унтраа", "блютүүтээ унтраачих", "блютүүтийг унтраагаач",
        "bluetooth унтрааж өг", "блютүүтээ унтраа",
    ],
}

EDIT_CMDS = {
    "copy": [
        "хуул", "хуулж ав", "үүнийг хуул", "хуулаач", "хуулчих", "сонгосноо хуул", "хуулж өг",
        "copy хий", "huul", "үүнийг хуулж ав", "хуулаад ав",
    ],
    "paste": [
        "буулга", "наа", "энд буулга", "буулгаач", "буулгачих", "хуулснаа буулга", "paste хий",
        "наачих", "энд наа", "буулгаж өг", "buulga",
    ],
    "cut": [
        "хайчил", "хайчилж ав", "үүнийг хайчил", "хайчлаач", "хайчилчих", "cut хий", "тайрч ав",
        "хайчилж өг",
    ],
    "undo": [
        "буцаа", "буцааж өг", "үйлдлийг буцаа", "буцаагаач", "буцаачих", "өмнөх үйлдлээ буцаа",
        "undo хий", "butsaa", "буцаа дээ", "сүүлийн үйлдлийг буцаа",
    ],
    "redo": [
        "дахин хий", "буцаасныг дахин хий", "дахин хийчих", "redo хий", "дахиад хий",
        "буцаасан үйлдлээ сэргээ", "дахиад хийчих", "дахин хийгээч",
    ],
    "save": [
        "хадгал", "хадгалчих", "хадгалаач", "файлаа хадгал", "хадгалж өг", "save хий",
        "энэ файлаа хадгал", "хадгал дээ", "hadgal", "ажлаа хадгал", "хадгалаарай",
    ],
    "select_all": [
        "бүгдийг сонго", "бүгдийг нь сонго", "бүгдийг сонгочих", "бүхнийг сонгооч", "бүгдийг нь сонгож ав",
        "бүгдийг нь тэмдэглэ", "select all хий", "бүх текстийг сонго",
    ],
    "zoom_in": [
        "томруул", "томруулж харуул", "томруулаач", "томруулчих", "ойртуул", "томруулж өг",
        "дэлгэцийг томруул", "zoom in хий", "арай томруул",
    ],
    "zoom_out": [
        "жижигрүүл", "жижигрүүлж харуул", "жижигрүүлээч", "жижигрүүлчих", "холдуул", "жижигрүүлж өг",
        "дэлгэцийг жижигрүүл", "zoom out хий", "арай жижигрүүл",
    ],
    "new_file": [
        "шинэ файл үүсгэ", "шинэ файл нээ", "шинэ баримт үүсгэ", "шинэ файл үүсгээч", "шинэ файл хийчих",
        "шинэ документ нээ",
    ],
    "print": [
        "хэвлэ", "хэвлээч", "хэвлэчих", "принт хий", "энэ файлаа хэвлэ", "хэвлэж өг",
    ],
    "refresh": [
        "шинэчил", "хуудсыг шинэчил", "дахин ачаал", "refresh хий", "хуудсаа шинэчилчих", "шинэчлээч",
    ],
    "go_back": [
        "буц", "хойшоо буц", "өмнөх хуудас руу буц", "буцаж оч", "арагшаа буц", "буцаад яв",
    ],
    "go_forward": [
        "урагшаа яв", "дараагийн хуудас руу оч", "урагшил", "урагшаа оч",
    ],
}
SAVE_AS = [
    ("өөр нэрээр хадгал", None), ("өөрөөр хадгал", None), ("save as хий", None),
    ("өөр нэрээр хадгалаач", None), ("шинэ нэрээр хадгал", None),
    ("тайлан гэж хадгал", "тайлан"), ("зураг гэж хадгал", "зураг"),
    ("report нэрээр хадгал", "report"), ("final гэж хадгал", "final"),
    ("төсөл гэж өөр нэрээр хадгал", "төсөл"), ("draft нэрээр хадгалаач", "draft"),
    ("notes гэж хадгалчих", "notes"),
]
FIND = [
    ("хай", None), ("хайлт хий", None), ("хайх цонх нээ", None), ("хайгаач", None),
    ("олж өг", None),
    ("алдаа гэж хай", "алдаа"), ("нийт дүн гэж хай", "нийт дүн"), ("error гэж хай", "error"),
    ("функц гэдэг үгийг хай", "функц"), ("Улаанбаатар гэж хай", "Улаанбаатар"),
    ("import гэж хайгаач", "import"),
]
APP_SPECIFIC = [
    ("фотошоп дээр шинэ давхарга үүсгэ", "new_layer"),
    ("photoshop deer shine layer uusge", "new_layer"),
    ("шинэ давхарга нэм", "new_layer"),
    ("шинэ layer үүсгэ", "new_layer"),
    ("шинэ давхарга үүсгээч", "new_layer"),
    ("давхарга нэмж өг", "new_layer"),
    ("шинэ давхарга үүсгэчих", "new_layer"),
    ("Photoshop дээр шинэ layer нэмээч", "new_layer"),
    ("шинэ леер үүсгэ", "new_layer"),
    ("эксел дээр мөр нэм", "insert_row"),
    ("excel deer mur nem", "insert_row"),
    ("мөр нэм", "insert_row"),
    ("шинэ мөр оруул", "insert_row"),
    ("мөр оруулаач", "insert_row"),
    ("доор нь мөр нэмж өг", "insert_row"),
    ("Excel дээр шинэ мөр нэмчих", "insert_row"),
    ("хүснэгтэд мөр нэм", "insert_row"),
    ("эксел дээр багана нэм", "insert_column"),
    ("багана нэм", "insert_column"),
    ("шинэ багана оруул", "insert_column"),
    ("багана оруулаач", "insert_column"),
    ("Excel дээр багана нэмчих", "insert_column"),
    ("хажууд нь багана нэмж өг", "insert_column"),
    ("кодоо форматла", "format_code"),
    ("код форматла", "format_code"),
    ("кодоо цэгцэл", "format_code"),
    ("vs code дээр кодоо форматла", "format_code"),
    ("кодоо форматлаач", "format_code"),
    ("кодоо янзалчих", "format_code"),
    ("format code хий", "format_code"),
    ("кодоо эмхэлж өг", "format_code"),
    ("kodo formatla", "format_code"),
]

SEARCH_QUERIES = [
    "монголын цаг агаар", "улаанбаатарын мэдээ", "python хичээл", "монгол дуу", "долларын ханш",
    "ойрхон кафе", "blender tutorial", "монголын түүх", "хямд нислэг", "эрүүл хоолны жор",
    "chatgpt", "машин засварын газар", "англи хэлний хичээл", "шинэ кино", "хөлбөмбөгийн мэдээ",
    "photoshop shortcut", "монгол бичиг", "цахим худалдаа", "номын сан", "excel formula",
]
SEARCH_T = [
    "{q} гэж хай", "{q} хайж өг", "интернэтээс {q} хай", "{q} гэж хайгаач", "гуглаас {q} хай",
    "{q} хай", "вэбээс {q} хайж өгөөч", "{q} тухай хай",
]
TYPE_TEXTS = [
    "сайн байна уу", "баярлалаа", "маргааш уулзъя", "тайлан бэлэн болсон", "hello world",
    "уулзалт 15 цагт", "монгол улс", "имэйл явуулсан", "ok", "төсвийн тооцоо", "шинэ санаа",
    "би одоо завгүй байна", "good morning", "хурал хойшилсон",
]
TYPE_T = ["{t} гэж бич", "{t} гэж бичээч", "{t} гэж шив", "{t} гэж биччих", "{t} гэж бичиж өг"]
SCROLL_DOWN = [
    "доош гүйлгэ", "доошоо гүйлгэ", "доош гулсуул", "доош буулга", "доош гүйлгээч",
    "доошоо гулсуулаач", "доош гүйлгэчих", "хуудсыг доош гүйлгэ", "доош scroll хий", "doosh guilge",
    "жаахан доош гүйлгэ", "доош нь гүйлгээд өг",
]
SCROLL_UP = [
    "дээш гүйлгэ", "дээшээ гүйлгэ", "дээш гулсуул", "дээш гарга", "дээш гүйлгээч",
    "дээшээ гулсуулаач", "дээш гүйлгэчих", "хуудсыг дээш гүйлгэ", "дээш scroll хий", "deesh guilge",
    "жаахан дээш гүйлгэ", "дээш нь гүйлгээд өг",
]
CLICK_TARGETS = [
    ("хадгалах товч", "хадгалах"), ("OK товч", "OK"), ("илгээх товч", "илгээх"),
    ("цуцлах товч", "цуцлах"), ("нэвтрэх товч", "нэвтрэх"), ("файл цэс", "Файл цэс"),
    ("дараах товч", "дараах"), ("хаах товч", "хаах"), ("татах товч", "татах"),
    ("Submit товч", "Submit"), ("тохиргооны дүрс", "тохиргоо"), ("эхлэх товч", "эхлэх"),
    ("засах цэс", "Засах цэс"), ("хайх товч", "хайх"),
]
CLICK_T = ["{t} дээр дар", "{t} дар", "{t} дээр дараач", "{t} дээр дарчих", "{t} дээр товшино уу", "{t} дээр нэг дар"]
URLS = [
    ("google.com", ["google.com", "гугл"]), ("facebook.com", ["facebook.com", "фэйсбүүк"]),
    ("gmail.com", ["gmail.com", "мэйл"]), ("github.com", ["github.com", "гитхаб"]),
    ("wikipedia.org", ["wikipedia.org", "википедиа"]), ("news.mn", ["news.mn"]),
    ("ikon.mn", ["ikon.mn"]), ("figma.com", ["figma.com"]),
]
URL_T = ["{u} руу ор", "{u} нээ", "{u} сайт руу ор", "{u} руу орооч", "{u} хуудас нээ"]
MEDIA = {
    "play_media": ["тоглуул", "дуугаа тоглуул", "үргэлжлүүлж тоглуул", "play хий", "хөгжмөө тоглуул", "тоглуулаач"],
    "pause_media": ["түр зогсоо", "дуугаа түр зогсоо", "pause хий", "хөгжмөө зогсоо", "түр зогсоогооч", "зогсоо"],
    "next_track": ["дараагийн дуу", "дараагийн дуу руу шилж", "дараагийн дууг тоглуул", "дараагийн дуу руу алгас"],
    "previous_track": ["өмнөх дуу", "өмнөх дуу руу буц", "өмнөх дууг тоглуул", "өмнөх дуу руугаа буцаа"],
}
VOL_LEVELS = [0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100]
VOL_T = ["дууг {n} болго", "дууг {n} хувь болго", "дууг {n} дээр тавь", "дууг {n} хувь дээр тохируул", "дуугаа {n} болгооч"]

CHAINS = {
    "open_chrome_youtube": (S(A("open_app", app="Chrome"), A("open_url", url="youtube.com")), [
        "хром нээгээд юүтүб ор", "хром нээгээд youtube руу ор", "chrome neegeed youtube or",
        "хром нээж байгаад юүтүб рүү ор", "хром нээ, дараа нь юүтүб ор", "хром нээгээд юүтүб нээ",
        "хром асаагаад юүтүб рүү орчих", "гугл хром нээгээд youtube.com руу ор",
    ]),
    "save_close": (S(A("save"), A("close_window")), [
        "энэ файлаа хадгалаад цонхоо хаа", "хадгалаад цонхоо хаачих", "файлаа хадгалаад цонхоо хаагаач",
        "хадгалчихаад цонхоо хаа", "save хийгээд цонхоо хаа", "hadgalaad tsonhoo haa",
        "ажлаа хадгалаад цонхоо хаа", "хадгалаад дараа нь цонхоо хаа",
    ]),
    "copy_paste": (S(A("copy"), A("paste")), [
        "хуулаад буулга", "хуулж аваад энд буулга", "үүнийг хуулаад наа", "хуулаад буулгачих",
        "copy хийгээд paste хий", "huulaad buulga", "хуулаад наачих",
    ]),
    "select_copy": (S(A("select_all"), A("copy")), [
        "бүгдийг сонгоод хуул", "бүгдийг нь сонгож аваад хуул", "бүгдийг сонгоод хуулчих",
        "бүхнийг сонгоод хуулаач", "бүгдийг нь сонгоод хуулж ав",
    ]),
    "undo_save": (S(A("undo"), A("save")), [
        "буцаагаад хадгал", "үйлдлээ буцаагаад хадгалчих", "буцаагаад файлаа хадгал",
        "буцаачихаад хадгал", "буцаагаад хадгалаач",
    ]),
    "mute_lock": (S(A("mute"), A("lock_screen")), [
        "дууг хаагаад дэлгэцээ түгж", "дууг унтраагаад компьютероо түгж", "дуугүй болгоод дэлгэцээ түгжчих",
        "дууг хаачихаад түгж",
    ]),
    "screenshot_paste": (S(A("screenshot"), A("paste")), [
        "дэлгэцийн зураг аваад буулга", "скриншот аваад энд буулга", "скрин аваад наа",
        "дэлгэцийн зураг авчихаад буулгачих",
    ]),
    "min_open_spotify": (S(A("minimize_window"), A("open_app", app="Spotify")), [
        "цонхоо багасгаад спотифай нээ", "цонхоо хураагаад spotify нээчих", "цонхоо багасгаад спотифай асаа",
        "цонх багасгаад спотифай нээгээч",
    ]),
    "excel_insert_save": (S(A("open_app", app="Excel"), A("insert_row"), A("save")), [
        "эксел нээгээд мөр нэмээд хадгал", "excel нээж мөр нэмээд хадгалчих", "эксел нээгээд шинэ мөр оруулаад хадгалаач",
    ]),
    "ps_layer": (S(A("switch_app", app="Photoshop"), A("new_layer")), [
        "фотошоп руу шилжээд шинэ давхарга үүсгэ", "photoshop руу очоод шинэ layer нэм",
        "фотошоп руу шилжээд шинэ давхарга нэмчих",
    ]),
    "vscode_format_save": (S(A("switch_app", app="VS Code"), A("format_code"), A("save")), [
        "vs code руу шилжээд кодоо форматлаад хадгал", "ви эс код руу очоод кодоо цэгцлээд хадгалчих",
        "vscode руу шилжээд кодоо форматлаад хадгалаач",
    ]),
    "voldown_pause": (S(A("volume_down"), A("pause_media")), [
        "дууг багасгаад түр зогсоо", "дууг бууруулаад дуугаа зогсоо", "дууг намсгаад түр зогсоочихооч",
    ]),
    "close_tab_reopen": (S(A("close_tab"), A("reopen_tab")), [
        "табаа хаагаад буцааж нээ", "энэ табыг хаачихаад буцааж нээчих", "таб хаагаад дахин нээ",
    ]),
    "wifi_off_sleep": (S(A("wifi_off"), A("sleep")), [
        "вайфай унтраагаад компьютероо унтуул", "wifi унтраагаад нойрны горимд оруул",
        "вайфайгаа унтраачихаад унтуулчих",
    ]),
    "cut_paste": (S(A("cut"), A("paste")), [
        "хайчлаад буулга", "хайчилж аваад энд наа", "үүнийг хайчлаад буулгачих", "хайчлаад энд буулгаач",
    ]),
    "zoom_screenshot": (S(A("zoom_in"), A("screenshot")), [
        "томруулаад дэлгэцийн зураг ав", "томруулчихаад скриншот ав", "ойртуулаад скрин авчих",
    ]),
    "max_snap": (S(A("maximize_window"), A("snap_window", side="left")), [
        "цонхоо томосгоод зүүн тийш наа", "цонхоо томосгочихоод зүүн талд байрлуул",
    ]),
    "save_close_app": (S(A("save"), A("close_app", app="Word")), [
        "хадгалаад ворд хаа", "файлаа хадгалаад ворд хаачих", "хадгалчихаад ворд хаагаач",
    ]),
    "open_blender_save": (S(A("open_app", app="Blender"), A("save")), [
        "блендер нээгээд хадгал", "blender нээж байгаад хадгалчих", "блендер нээгээд хадгалаач",
    ]),
}
CHAIN_EXTRA = [
    ("шинэ таб нээгээд монголын мэдээ хай", S(A("new_tab"), A("web_search", query="монголын мэдээ"))),
    ("шинэ таб нээж python хичээл хай", S(A("new_tab"), A("web_search", query="python хичээл"))),
    ("шинэ таб нээгээд цаг агаар хайгаач", S(A("new_tab"), A("web_search", query="цаг агаар"))),
    ("долларын ханш хайгаад доош гүйлгэ", S(A("web_search", query="долларын ханш"), A("scroll", direction="down"))),
    ("монгол дуу хайгаад доошоо гүйлгээч", S(A("web_search", query="монгол дуу"), A("scroll", direction="down"))),
    ("өөр нэрээр хадгалаад хэвлэ", S(A("save_as"), A("print"))),
    ("өөрөөр хадгалчихаад хэвлээч", S(A("save_as"), A("print"))),
    ("доош гүйлгээд дараах товч дээр дар", S(A("scroll", direction="down"), A("click", target="дараах"))),
    ("доошоо гүйлгээд үргэлжлүүлэх товч дар", S(A("scroll", direction="down"), A("click", target="үргэлжлүүлэх"))),
    ("терминал нээгээд ls гэж бич", S(A("open_app", app="Terminal"), A("type_text", text="ls"))),
    ("терминал нээж git status гэж биччих", S(A("open_app", app="Terminal"), A("type_text", text="git status"))),
    ("ворд нээгээд сайн байна уу гэж бич", S(A("open_app", app="Word"), A("type_text", text="сайн байна уу"))),
    ("хром нээгээд gmail.com руу ор", S(A("open_app", app="Chrome"), A("open_url", url="gmail.com"))),
    ("хром нээж github.com руу орооч", S(A("open_app", app="Chrome"), A("open_url", url="github.com"))),
    ("хадгалаад хаасан табаа буцааж нээ", S(A("save"), A("reopen_tab"))),
    ("дууг 20 болгоод спотифай нээ", S(A("set_volume", level=20), A("open_app", app="Spotify"))),
    ("цонхоо баруун тийш наагаад эксел нээ", S(A("snap_window", side="right"), A("open_app", app="Excel"))),
    ("хуулаад шинэ файл үүсгээд буулга", S(A("copy"), A("new_file"), A("paste"))),
    ("фотошоп нээгээд шинэ давхарга үүсгээд хадгал", S(A("open_app", app="Photoshop"), A("new_layer"), A("save"))),
    ("автокад нээгээд хадгалаад хаа", S(A("open_app", app="AutoCAD"), A("save"), A("close_window"))),
    ("дууг нэмээд дараагийн дуу руу шилж", S(A("volume_up"), A("next_track"))),
    ("буцаагаад дахин хий", S(A("undo"), A("redo"))),
    ("хайгаад error гэж бич", S(A("find"), A("type_text", text="error"))),
    ("эксел нээгээд багана нэмээд хадгал", S(A("open_app", app="Excel"), A("insert_column"), A("save"))),
    ("телеграм нээгээд баярлалаа гэж бич", S(A("open_app", app="Telegram"), A("type_text", text="баярлалаа"))),
    ("дууг хаагаад дэлгэцийн зураг ав", S(A("mute"), A("screenshot"))),
    ("шинэ таб нээгээд news.mn руу ор", S(A("new_tab"), A("open_url", url="news.mn"))),
    ("бүгдийг сонгоод хайчил", S(A("select_all"), A("cut"))),
    ("цонхоо зүүн тийш наагаад хром нээ", S(A("snap_window", side="left"), A("open_app", app="Chrome"))),
    ("файлаа хадгалаад хэвлэ", S(A("save"), A("print"))),
]

UNKNOWN = [
    "өнөөдөр ямар өдөр вэ", "чи хэн бэ", "надад нэг юм хэлээч", "ммм ээ", "за тэгээд",
    "юу гэсэн үг вэ", "аа тийм үү", "энэ юу юм бэ",
]

FRONT_VOWELS = set("эөүе")
BACK_VOWELS = set("аоуяё")


def harmonize(text: str) -> str:
    """Apply Mongolian vowel harmony to the dative suffix: 'блендер руу' -> 'блендер рүү'."""
    def repl(m):
        word = m.group(1)
        vowels = [c for c in word.lower() if c in FRONT_VOWELS or c in BACK_VOWELS]
        if vowels and vowels[-1] in FRONT_VOWELS:
            return word + " рүү" + m.group(2)
        return m.group(0)
    text = re.sub(r"(\S+) руу(\b)", repl, text)
    return text.replace("tab аа", "tab-аа")


def build_dive() -> list:
    rng = random.Random(SEED)
    out = []

    def add(utt, obj, cat):
        out.append((harmonize(utt.strip()), obj, cat))

    for app, forms in APPS.items():
        for i, form in enumerate(forms):
            latin = form.isascii()
            t_open = OPEN_LATIN if latin else OPEN_T
            t_close = CLOSE_APP_LATIN if latin else CLOSE_APP_T
            t_switch = SWITCH_LATIN if latin else SWITCH_T
            for k in range(3):
                add(t_open[(i * 3 + k) % len(t_open)].format(a=form), A("open_app", app=app), "app")
            for k in range(2):
                add(t_close[(i * 2 + k) % len(t_close)].format(a=form), A("close_app", app=app), "app")
            add(t_switch[i % len(t_switch)].format(a=form), A("switch_app", app=app), "app")

    for action, utts in WINDOW_CMDS.items():
        for u in utts:
            add(u, A(action), "window")
    for u in SNAP_LEFT:
        add(u, A("snap_window", side="left"), "window")
    for u in SNAP_RIGHT:
        add(u, A("snap_window", side="right"), "window")
    for action, utts in SYSTEM_CMDS.items():
        for u in utts:
            add(u, A(action), "system")
    for n in VOL_LEVELS:
        for tpl in VOL_T[:3]:
            add(tpl.format(n=n), A("set_volume", level=n), "system")
    for action, utts in EDIT_CMDS.items():
        for u in utts:
            add(u, A(action), "edit")
    for u, fn in SAVE_AS:
        add(u, A("save_as", filename=fn) if fn else A("save_as"), "edit")
    for u, q in FIND:
        add(u, A("find", query=q) if q else A("find"), "edit")
    for u, action in APP_SPECIFIC:
        add(u, A(action), "edit")

    for i, q in enumerate(SEARCH_QUERIES):
        for k in range(2):
            add(SEARCH_T[(i * 2 + k) % len(SEARCH_T)].format(q=q), A("web_search", query=q), "web")
    for i, t in enumerate(TYPE_TEXTS):
        for k in range(2):
            add(TYPE_T[(i * 2 + k) % len(TYPE_T)].format(t=t), A("type_text", text=t), "web")
    for u in SCROLL_DOWN:
        add(u, A("scroll", direction="down"), "web")
    for u in SCROLL_UP:
        add(u, A("scroll", direction="up"), "web")
    for i, (spoken, target) in enumerate(CLICK_TARGETS):
        for k in range(2):
            add(CLICK_T[(i * 2 + k) % len(CLICK_T)].format(t=spoken), A("click", target=target), "web")
    for i, (url, forms) in enumerate(URLS):
        for j, f in enumerate(forms):
            for k in range(2):
                add(URL_T[(i + j + k) % len(URL_T)].format(u=f), A("open_url", url=url), "web")
    for action, utts in MEDIA.items():
        for u in utts:
            add(u, A(action), "media")
    for steps, utts in CHAINS.values():
        for u in utts:
            add(u, steps, "chain")
    for u, steps in CHAIN_EXTRA:
        add(u, steps, "chain")
    for u in UNKNOWN:
        add(u, A("unknown"), "unknown")

    rng.shuffle(out)
    return out

# Rainy Lens data: (English UI string, Mongolian translation, app)
LENS_BASE = [
    ("Layers", "Давхаргууд", "Photoshop"),
    ("New Layer", "Шинэ давхарга", "Photoshop"),
    ("Duplicate Layer", "Давхаргыг хувилах", "Photoshop"),
    ("Delete Layer", "Давхаргыг устгах", "Photoshop"),
    ("Layer Mask", "Давхаргын маск", "Photoshop"),
    ("Add Layer Mask", "Давхаргын маск нэмэх", "Photoshop"),
    ("Clipping Mask", "Хязгаарлах маск", "Photoshop"),
    ("Blending Mode", "Холих горим", "Photoshop"),
    ("Opacity", "Тунгалаг бус байдал", "Photoshop"),
    ("Fill", "Дүүргэлт", "Photoshop"),
    ("Merge Down", "Доош нэгтгэх", "Photoshop"),
    ("Merge Visible", "Харагдах давхаргуудыг нэгтгэх", "Photoshop"),
    ("Flatten Image", "Зургийг нэгтгэх", "Photoshop"),
    ("Smart Object", "Ухаалаг объект", "Photoshop"),
    ("Convert to Smart Object", "Ухаалаг объект болгох", "Photoshop"),
    ("Adjustment Layer", "Тохируулгын давхарга", "Photoshop"),
    ("Hue/Saturation", "Өнгө/Ханалт", "Photoshop"),
    ("Curves", "Муруй", "Photoshop"),
    ("Levels", "Түвшин", "Photoshop"),
    ("Color Balance", "Өнгөний тэнцвэр", "Photoshop"),
    ("Brightness/Contrast", "Гэрэлтүүлэг/Тодосгол", "Photoshop"),
    ("Black & White", "Хар цагаан", "Photoshop"),
    ("Vibrance", "Өнгөний эрч", "Photoshop"),
    ("Exposure", "Гэрэлд өртөлт", "Photoshop"),
    ("Gaussian Blur", "Гаусс бүдгэрүүлэлт", "Photoshop"),
    ("Motion Blur", "Хөдөлгөөний бүдгэрүүлэлт", "Photoshop"),
    ("Sharpen", "Тодруулах", "Photoshop"),
    ("Content-Aware Fill", "Агуулгад суурилсан дүүргэлт", "Photoshop"),
    ("Free Transform", "Чөлөөт хувиргалт", "Photoshop"),
    ("Transform", "Хувиргах", "Photoshop"),
    ("Select Subject", "Объектыг сонгох", "Photoshop"),
    ("Select and Mask", "Сонгоод масклах", "Photoshop"),
    ("Inverse Selection", "Сонголтыг урвуулах", "Photoshop"),
    ("Deselect", "Сонголтыг болих", "Photoshop"),
    ("Feather", "Зөөлрүүлэх", "Photoshop"),
    ("Brush Tool", "Бийр хэрэгсэл", "Photoshop"),
    ("Eraser Tool", "Баллуур хэрэгсэл", "Photoshop"),
    ("Clone Stamp Tool", "Хувилагч тамга", "Photoshop"),
    ("Healing Brush Tool", "Засварлагч бийр", "Photoshop"),
    ("Crop Tool", "Тайрах хэрэгсэл", "Photoshop"),
    ("Move Tool", "Зөөх хэрэгсэл", "Photoshop"),
    ("Pen Tool", "Үзэг хэрэгсэл", "Photoshop"),
    ("Gradient Tool", "Градиент хэрэгсэл", "Photoshop"),
    ("Paint Bucket Tool", "Будгийн хувин", "Photoshop"),
    ("Eyedropper Tool", "Дуслагуур", "Photoshop"),
    ("Magic Wand Tool", "Шидэт саваа", "Photoshop"),
    ("Lasso Tool", "Уурга хэрэгсэл", "Photoshop"),
    ("Marquee Tool", "Хүрээ сонгох хэрэгсэл", "Photoshop"),
    ("Type Tool", "Текст хэрэгсэл", "Photoshop"),
    ("History", "Түүх", "Photoshop"),
    ("Channels", "Сувгууд", "Photoshop"),
    ("Paths", "Замууд", "Photoshop"),
    ("Swatches", "Өнгөний дээж", "Photoshop"),
    ("Canvas Size", "Зургийн талбайн хэмжээ", "Photoshop"),
    ("Image Size", "Зургийн хэмжээ", "Photoshop"),
    ("Resolution", "Нягтрал", "Photoshop"),
    ("Save for Web", "Вэбэд зориулж хадгалах", "Photoshop"),
    ("Export As...", "Өөр хэлбэрээр экспортлох...", "Photoshop"),
    ("Quick Export as PNG", "PNG болгон хурдан экспортлох", "Photoshop"),
    ("Place Embedded...", "Шигтгэж байрлуулах...", "Photoshop"),
    ("Rasterize Layer", "Давхаргыг растер болгох", "Photoshop"),
    ("Layer Style", "Давхаргын загвар", "Photoshop"),
    ("Drop Shadow", "Тусах сүүдэр", "Photoshop"),
    ("Stroke", "Хүрээ зураас", "Photoshop"),
    ("Outer Glow", "Гадаад туяа", "Photoshop"),
    ("Lock Transparent Pixels", "Тунгалаг пикселийг түгжих", "Photoshop"),
    ("Snap to Grid", "Торонд наалдуулах", "Photoshop"),
    ("Show Rulers", "Шугам харуулах", "Photoshop"),
    ("Scratch Disk Full", "Түр хадгалах диск дүүрсэн", "Photoshop"),
    ("Could not complete your request because there is not enough memory (RAM).", "Санах ой (RAM) хүрэлцэхгүй тул хүсэлтийг гүйцэтгэж чадсангүй.", "Photoshop"),
    ("Timeline", "Цагийн шугам", "Premiere Pro"),
    ("Sequence", "Дараалал", "Premiere Pro"),
    ("New Sequence", "Шинэ дараалал", "Premiere Pro"),
    ("Project Panel", "Төслийн самбар", "Premiere Pro"),
    ("Source Monitor", "Эх монитор", "Premiere Pro"),
    ("Program Monitor", "Гаралтын монитор", "Premiere Pro"),
    ("Razor Tool", "Зүсэх хэрэгсэл", "Premiere Pro"),
    ("Ripple Edit Tool", "Гулсуулж засах хэрэгсэл", "Premiere Pro"),
    ("Rolling Edit Tool", "Өнхрүүлж засах хэрэгсэл", "Premiere Pro"),
    ("Slip Tool", "Гулсуулах хэрэгсэл", "Premiere Pro"),
    ("Add Keyframe", "Түлхүүр кадр нэмэх", "Premiere Pro"),
    ("Keyframe", "Түлхүүр кадр", "Premiere Pro"),
    ("Effects Controls", "Эффектийн удирдлага", "Premiere Pro"),
    ("Lumetri Color", "Lumetri өнгө", "Premiere Pro"),
    ("Color Grading", "Өнгө засвар", "Premiere Pro"),
    ("Basic Correction", "Үндсэн засвар", "Premiere Pro"),
    ("White Balance", "Цагаан тэнцвэр", "Premiere Pro"),
    ("Temperature", "Температур", "Premiere Pro"),
    ("Tint", "Өнгөний хазайлт", "Premiere Pro"),
    ("Highlights", "Гэрэлтэй хэсэг", "Premiere Pro"),
    ("Shadows", "Сүүдэр", "Premiere Pro"),
    ("Saturation", "Ханалт", "Premiere Pro"),
    ("Audio Track Mixer", "Дууны зам холигч", "Premiere Pro"),
    ("Export Media", "Медиа экспортлох", "Premiere Pro"),
    ("Render In to Out", "Эхлэлээс төгсгөл хүртэл рендер хийх", "Premiere Pro"),
    ("Nest", "Үүрлэх", "Premiere Pro"),
    ("Playback Resolution", "Тоглуулах нягтрал", "Premiere Pro"),
    ("Frame Rate", "Кадрын хурд", "Premiere Pro"),
    ("Media Offline", "Медиа олдсонгүй", "Premiere Pro"),
    ("Link Media", "Медиаг холбох", "Premiere Pro"),
    ("Transition", "Шилжилт", "Premiere Pro"),
    ("Cross Dissolve", "Зөрүүлж уусгах", "Premiere Pro"),
    ("Marker", "Тэмдэглэгээ", "Premiere Pro"),
    ("Snapping", "Наалдуулалт", "Premiere Pro"),
    ("Speed/Duration", "Хурд/Үргэлжлэх хугацаа", "Premiere Pro"),
    ("Frame", "Хүрээ", "Figma"),
    ("Auto Layout", "Автомат байрлуулалт", "Figma"),
    ("Components", "Компонентууд", "Figma"),
    ("Create Component", "Компонент үүсгэх", "Figma"),
    ("Detach Instance", "Хувилбарыг салгах", "Figma"),
    ("Constraints", "Хязгаарлалтууд", "Figma"),
    ("Prototype", "Прототип", "Figma"),
    ("Inspect", "Шалгах", "Figma"),
    ("Share", "Хуваалцах", "Figma"),
    ("Copy as PNG", "PNG болгон хуулах", "Figma"),
    ("Flatten Selection", "Сонголтыг нэгтгэх", "Figma"),
    ("Outline Stroke", "Зураасыг контур болгох", "Figma"),
    ("Union Selection", "Сонголтыг нэгтгэх", "Figma"),
    ("Subtract Selection", "Сонголтыг хасах", "Figma"),
    ("Align Left", "Зүүн тийш зэрэгцүүлэх", "Figma"),
    ("Align Center", "Голлуулан зэрэгцүүлэх", "Figma"),
    ("Distribute Spacing", "Зайг жигд хуваарилах", "Figma"),
    ("Corner Radius", "Булангийн радиус", "Figma"),
    ("Blend Mode", "Холих горим", "Figma"),
    ("Assets", "Нөөцүүд", "Figma"),
    ("Pages", "Хуудсууд", "Figma"),
    ("Show Comments", "Сэтгэгдэл харуулах", "Figma"),
    ("Version History", "Хувилбарын түүх", "Figma"),
    ("Missing Fonts", "Фонт олдсонгүй", "Figma"),
    ("Extrude", "Шахаж гаргах", "AutoCAD"),
    ("Revolve", "Эргүүлж үүсгэх", "AutoCAD"),
    ("Sweep", "Замаар шүүрдэх", "AutoCAD"),
    ("Loft", "Огтлолоор үүсгэх", "AutoCAD"),
    ("Fillet", "Бөөрөнхийлөх", "AutoCAD"),
    ("Chamfer", "Налуулах", "AutoCAD"),
    ("Trim", "Тайрах", "AutoCAD"),
    ("Extend", "Сунгах", "AutoCAD"),
    ("Offset", "Зэрэгцээ хуулах", "AutoCAD"),
    ("Mirror", "Толин тусгал", "AutoCAD"),
    ("Array", "Массив", "AutoCAD"),
    ("Polyline", "Олон хэрчимт шугам", "AutoCAD"),
    ("Hatch", "Штрихлэх", "AutoCAD"),
    ("Dimension", "Хэмжээс", "AutoCAD"),
    ("Linear Dimension", "Шугаман хэмжээс", "AutoCAD"),
    ("Object Snap", "Объектод наалдах", "AutoCAD"),
    ("Ortho Mode", "Тэгш өнцгийн горим", "AutoCAD"),
    ("Polar Tracking", "Туйлт мөрдөлт", "AutoCAD"),
    ("Layer Properties", "Давхаргын шинж чанар", "AutoCAD"),
    ("Model Space", "Загварын орон зай", "AutoCAD"),
    ("Paper Space", "Цаасны орон зай", "AutoCAD"),
    ("Layout", "Байршил", "AutoCAD"),
    ("Viewport", "Харах цонх", "AutoCAD"),
    ("Plot", "Хэвлэх", "AutoCAD"),
    ("Plot Style", "Хэвлэх загвар", "AutoCAD"),
    ("Block", "Блок", "AutoCAD"),
    ("Insert Block", "Блок оруулах", "AutoCAD"),
    ("Explode", "Задлах", "AutoCAD"),
    ("Properties", "Шинж чанар", "AutoCAD"),
    ("Command:", "Команд:", "AutoCAD"),
    ("Specify first point:", "Эхний цэгийг заана уу:", "AutoCAD"),
    ("Specify next point:", "Дараагийн цэгийг заана уу:", "AutoCAD"),
    ("Select objects:", "Объектуудыг сонгоно уу:", "AutoCAD"),
    ("Unknown command", "Тодорхойгүй команд", "AutoCAD"),
    ("Drawing Recovery Manager", "Зураг сэргээх менежер", "AutoCAD"),
    ("Regenerate Model", "Загварыг дахин үүсгэх", "AutoCAD"),
    ("Units", "Нэгж", "AutoCAD"),
    ("Scale", "Масштаб", "AutoCAD"),
    ("Rotate", "Эргүүлэх", "AutoCAD"),
    ("Stretch", "Сунгаж татах", "AutoCAD"),
    ("Bevel", "Ирмэг налуулах", "Blender"),
    ("Subdivision Surface", "Гадаргуу хуваах", "Blender"),
    ("Modifiers", "Модификаторууд", "Blender"),
    ("Add Modifier", "Модификатор нэмэх", "Blender"),
    ("Mesh", "Тор", "Blender"),
    ("Vertex", "Орой", "Blender"),
    ("Edge", "Ирмэг", "Blender"),
    ("Face", "Тал", "Blender"),
    ("Loop Cut", "Гогцоо зүсэлт", "Blender"),
    ("Knife", "Хутга", "Blender"),
    ("Inset Faces", "Тал дотогш оруулах", "Blender"),
    ("Merge Vertices", "Оройнуудыг нэгтгэх", "Blender"),
    ("Shade Smooth", "Гөлгөр сүүдэрлэлт", "Blender"),
    ("Shade Flat", "Хавтгай сүүдэрлэлт", "Blender"),
    ("Object Mode", "Объектын горим", "Blender"),
    ("Edit Mode", "Засварлах горим", "Blender"),
    ("Sculpt Mode", "Баримлын горим", "Blender"),
    ("Weight Paint", "Жин будах", "Blender"),
    ("Armature", "Араг яс", "Blender"),
    ("Rigging", "Араг яс угсрах", "Blender"),
    ("Render", "Рендер", "Blender"),
    ("Render Image", "Зураг рендер хийх", "Blender"),
    ("Render Animation", "Анимаци рендер хийх", "Blender"),
    ("Render Engine", "Рендер хөдөлгүүр", "Blender"),
    ("Samples", "Дээж", "Blender"),
    ("Denoise", "Шуугиан арилгах", "Blender"),
    ("Material", "Материал", "Blender"),
    ("Shader Editor", "Шейдер засварлагч", "Blender"),
    ("UV Editor", "UV засварлагч", "Blender"),
    ("Unwrap", "UV задлах", "Blender"),
    ("Outliner", "Бүтцийн жагсаалт", "Blender"),
    ("Geometry Nodes", "Геометрийн зангилаа", "Blender"),
    ("Apply Transform", "Хувиргалтыг хэрэглэх", "Blender"),
    ("Origin to Geometry", "Эхийг геометр рүү", "Blender"),
    ("Solidify", "Зузаан болгох", "Blender"),
    ("Boolean", "Буль үйлдэл", "Blender"),
    ("Array Modifier", "Массив модификатор", "Blender"),
    ("Camera View", "Камерын харагдац", "Blender"),
    ("Orthographic", "Ортогональ", "Blender"),
    ("Perspective", "Перспектив", "Blender"),
    ("Explorer", "Хөтөч", "VS Code"),
    ("Search", "Хайлт", "VS Code"),
    ("Source Control", "Эх код удирдлага", "VS Code"),
    ("Run and Debug", "Ажиллуулах ба дибаг", "VS Code"),
    ("Extensions", "Өргөтгөлүүд", "VS Code"),
    ("Commit", "Баталгаажуулах", "VS Code"),
    ("Commit & Push", "Баталгаажуулаад илгээх", "VS Code"),
    ("Push", "Илгээх", "VS Code"),
    ("Pull", "Татах", "VS Code"),
    ("Sync Changes", "Өөрчлөлтийг синк хийх", "VS Code"),
    ("Stage Changes", "Өөрчлөлтийг шатанд оруулах", "VS Code"),
    ("Discard Changes", "Өөрчлөлтийг хаях", "VS Code"),
    ("Merge Conflict", "Нэгтгэлийн зөрчил", "VS Code"),
    ("Accept Current Change", "Одоогийн өөрчлөлтийг авах", "VS Code"),
    ("Accept Incoming Change", "Ирж буй өөрчлөлтийг авах", "VS Code"),
    ("Accept Both Changes", "Хоёр өөрчлөлтийг хоёуланг авах", "VS Code"),
    ("Resolve in Merge Editor", "Нэгтгэл засварлагчаар шийдэх", "VS Code"),
    ("Create Branch...", "Салбар үүсгэх...", "VS Code"),
    ("Checkout to...", "Салбар руу шилжих...", "VS Code"),
    ("Publish Branch", "Салбарыг нийтлэх", "VS Code"),
    ("Toggle Breakpoint", "Таслах цэг асаах/унтраах", "VS Code"),
    ("Add Conditional Breakpoint...", "Нөхцөлт таслах цэг нэмэх...", "VS Code"),
    ("Step Over", "Алгасаж алхах", "VS Code"),
    ("Step Into", "Дотогш алхах", "VS Code"),
    ("Step Out", "Гадагш алхах", "VS Code"),
    ("Continue", "Үргэлжлүүлэх", "VS Code"),
    ("Restart Debugging", "Дибагийг дахин эхлүүлэх", "VS Code"),
    ("Stop Debugging", "Дибагийг зогсоох", "VS Code"),
    ("Call Stack", "Дуудлагын стек", "VS Code"),
    ("Watch", "Хянах", "VS Code"),
    ("Variables", "Хувьсагчид", "VS Code"),
    ("Terminal", "Терминал", "VS Code"),
    ("New Terminal", "Шинэ терминал", "VS Code"),
    ("Split Terminal", "Терминал хуваах", "VS Code"),
    ("Problems", "Асуудлууд", "VS Code"),
    ("Output", "Гаралт", "VS Code"),
    ("Debug Console", "Дибаг консол", "VS Code"),
    ("Format Document", "Баримтыг форматлах", "VS Code"),
    ("Format Selection", "Сонголтыг форматлах", "VS Code"),
    ("Rename Symbol", "Тэмдэгтийн нэр солих", "VS Code"),
    ("Go to Definition", "Тодорхойлолт руу очих", "VS Code"),
    ("Go to References", "Ишлэл рүү очих", "VS Code"),
    ("Find All References", "Бүх ишлэлийг олох", "VS Code"),
    ("Quick Fix...", "Хурдан засвар...", "VS Code"),
    ("Refactor...", "Рефактор хийх...", "VS Code"),
    ("Command Palette", "Командын самбар", "VS Code"),
    ("Toggle Word Wrap", "Үг мөр шилжүүлэлт", "VS Code"),
    ("Zen Mode", "Зэн горим", "VS Code"),
    ("Auto Save", "Автомат хадгалалт", "VS Code"),
    ("Unsaved Changes", "Хадгалаагүй өөрчлөлт", "VS Code"),
    ("Do you want to save the changes you made?", "Хийсэн өөрчлөлтөө хадгалах уу?", "VS Code"),
    ("Don't Save", "Хадгалахгүй", "VS Code"),
    ("The file is not displayed because it is binary.", "Хоёртын файл тул харуулах боломжгүй.", "VS Code"),
    ("No Problems have been detected in the workspace.", "Ажлын орчинд асуудал илрээгүй.", "VS Code"),
    ("Select Interpreter", "Интерпретатор сонгох", "VS Code"),
    ("Trust the authors of this folder?", "Энэ хавтасны зохиогчдод итгэх үү?", "VS Code"),
    ("Yes, I trust the authors", "Тийм, зохиогчдод итгэж байна", "VS Code"),
    ("Reload Window", "Цонхыг дахин ачаалах", "VS Code"),
    ("Ln 12, Col 4", "Мөр 12, Багана 4", "VS Code"),
    ("Spaces: 4", "Зай: 4", "VS Code"),
    ("Pivot Table", "Нэгтгэл хүснэгт", "Excel"),
    ("Insert Pivot Table", "Нэгтгэл хүснэгт оруулах", "Excel"),
    ("Conditional Formatting", "Нөхцөлт форматлал", "Excel"),
    ("Freeze Panes", "Хэсгийг бэхлэх", "Excel"),
    ("Unfreeze Panes", "Бэхэлгээг болих", "Excel"),
    ("Freeze Top Row", "Дээд мөрийг бэхлэх", "Excel"),
    ("Freeze First Column", "Эхний баганыг бэхлэх", "Excel"),
    ("Data Validation", "Өгөгдөл шалгах", "Excel"),
    ("Remove Duplicates", "Давхардлыг арилгах", "Excel"),
    ("Text to Columns", "Текстийг баганад хуваах", "Excel"),
    ("Sort A to Z", "А-аас Я хүртэл эрэмбэлэх", "Excel"),
    ("Filter", "Шүүлтүүр", "Excel"),
    ("Clear Filter", "Шүүлтүүрийг цэвэрлэх", "Excel"),
    ("Insert Function", "Функц оруулах", "Excel"),
    ("Formula Bar", "Томьёоны мөр", "Excel"),
    ("AutoSum", "Автомат нийлбэр", "Excel"),
    ("Name Manager", "Нэрийн менежер", "Excel"),
    ("Protect Sheet", "Хуудсыг хамгаалах", "Excel"),
    ("Protect Workbook", "Ажлын дэвтрийг хамгаалах", "Excel"),
    ("Merge & Center", "Нэгтгээд голлуулах", "Excel"),
    ("Wrap Text", "Текстийг мөр шилжүүлэх", "Excel"),
    ("Number Format", "Тооны формат", "Excel"),
    ("Accounting", "Нягтлан бодох", "Excel"),
    ("Percentage", "Хувь", "Excel"),
    ("Paste Special", "Тусгай буулгалт", "Excel"),
    ("Paste Values", "Утгыг буулгах", "Excel"),
    ("Insert Row", "Мөр оруулах", "Excel"),
    ("Insert Column", "Багана оруулах", "Excel"),
    ("Delete Cells", "Нүд устгах", "Excel"),
    ("Row Height", "Мөрийн өндөр", "Excel"),
    ("Column Width", "Баганын өргөн", "Excel"),
    ("AutoFit Column Width", "Баганын өргөнийг автоматаар тааруулах", "Excel"),
    ("Print Area", "Хэвлэх хэсэг", "Excel"),
    ("Page Setup", "Хуудасны тохиргоо", "Excel"),
    ("Page Layout", "Хуудасны байрлал", "Excel"),
    ("#DIV/0!", "#DIV/0!", "Excel"),
    ("#VALUE!", "#VALUE!", "Excel"),
    ("#REF!", "#REF!", "Excel"),
    ("#N/A", "#N/A", "Excel"),
    ("#NAME?", "#NAME?", "Excel"),
    ("Circular Reference Warning", "Тойрог ишлэлийн анхааруулга", "Excel"),
    ("The formula you typed contains an error.", "Таны бичсэн томьёонд алдаа байна.", "Excel"),
    ("Mail Merge", "Захидал нэгтгэх", "Word"),
    ("Start Mail Merge", "Захидал нэгтгэж эхлэх", "Word"),
    ("Select Recipients", "Хүлээн авагчдыг сонгох", "Word"),
    ("Insert Merge Field", "Нэгтгэх талбар оруулах", "Word"),
    ("Finish & Merge", "Дуусгаад нэгтгэх", "Word"),
    ("Track Changes", "Өөрчлөлтийг хянах", "Word"),
    ("Accept All Changes", "Бүх өөрчлөлтийг хүлээн авах", "Word"),
    ("Table of Contents", "Гарчиг", "Word"),
    ("Insert Footnote", "Зүүлт оруулах", "Word"),
    ("Page Break", "Хуудас таслах", "Word"),
    ("Header & Footer", "Толгой ба хөл хэсэг", "Word"),
    ("Word Count", "Үгийн тоо", "Word"),
    ("Spelling & Grammar", "Зөв бичих ба дүрэм", "Word"),
    ("Slide Show", "Слайд үзүүлэн", "PowerPoint"),
    ("From Beginning", "Эхнээс нь", "PowerPoint"),
    ("Slide Master", "Үндсэн слайд", "PowerPoint"),
    ("Transitions", "Шилжилтүүд", "PowerPoint"),
    ("Animations", "Анимациуд", "PowerPoint"),
    ("Presenter View", "Илтгэгчийн харагдац", "PowerPoint"),
    ("File", "Файл", "OS"),
    ("Edit", "Засах", "OS"),
    ("View", "Харагдац", "OS"),
    ("Tools", "Хэрэгслүүд", "OS"),
    ("Window", "Цонх", "OS"),
    ("Help", "Тусламж", "OS"),
    ("Save", "Хадгалах", "OS"),
    ("Save As...", "Өөр нэрээр хадгалах...", "OS"),
    ("Open...", "Нээх...", "OS"),
    ("Close", "Хаах", "OS"),
    ("Cancel", "Цуцлах", "OS"),
    ("Apply", "Хэрэглэх", "OS"),
    ("OK", "OK", "OS"),
    ("Yes", "Тийм", "OS"),
    ("No", "Үгүй", "OS"),
    ("Retry", "Дахин оролдох", "OS"),
    ("Ignore", "Үл тоох", "OS"),
    ("Abort", "Зогсоох", "OS"),
    ("Next", "Дараах", "OS"),
    ("Back", "Буцах", "OS"),
    ("Finish", "Дуусгах", "OS"),
    ("Browse...", "Сонгох...", "OS"),
    ("Settings", "Тохиргоо", "OS"),
    ("Preferences...", "Тохиргоо...", "OS"),
    ("System Settings", "Системийн тохиргоо", "OS"),
    ("Network & Internet", "Сүлжээ ба интернет", "OS"),
    ("Bluetooth & devices", "Bluetooth ба төхөөрөмжүүд", "OS"),
    ("Windows Update", "Windows шинэчлэлт", "OS"),
    ("Check for updates", "Шинэчлэлт шалгах", "OS"),
    ("Restart now", "Одоо дахин асаах", "OS"),
    ("Privacy & Security", "Нууцлал ба аюулгүй байдал", "OS"),
    ("Allow", "Зөвшөөрөх", "OS"),
    ("Don't Allow", "Зөвшөөрөхгүй", "OS"),
    ("Deny", "Татгалзах", "OS"),
    ("Allow access", "Хандахыг зөвшөөрөх", "OS"),
    ("This app wants to access your camera.", "Энэ апп камерт хандахыг хүсэж байна.", "OS"),
    ("Allow this app to access your microphone?", "Энэ аппад микрофонд хандахыг зөвшөөрөх үү?", "OS"),
    ("Do you want to allow this app to make changes to your device?", "Энэ аппад төхөөрөмжид өөрчлөлт оруулахыг зөвшөөрөх үү?", "OS"),
    ("Administrator permission required", "Администраторын зөвшөөрөл шаардлагатай", "OS"),
    ("Access denied", "Хандах эрхгүй", "OS"),
    ("Permission denied", "Зөвшөөрөл олгогдоогүй", "OS"),
    ("No internet connection", "Интернэт холболтгүй", "OS"),
    ("Network cable unplugged", "Сүлжээний кабель салгагдсан", "OS"),
    ("Can't connect to this network", "Энэ сүлжээнд холбогдож чадсангүй", "OS"),
    ("The network password is incorrect.", "Сүлжээний нууц үг буруу байна.", "OS"),
    ("Low disk space", "Дискний зай багассан", "OS"),
    ("There is not enough space on the disk.", "Дискэнд хангалттай зай алга.", "OS"),
    ("Disk is almost full", "Диск бараг дүүрсэн", "OS"),
    ("The disk is write-protected.", "Диск бичихээс хамгаалагдсан.", "OS"),
    ("The file is in use by another program.", "Файлыг өөр програм ашиглаж байна.", "OS"),
    ("File not found", "Файл олдсонгүй", "OS"),
    ("The file name is not valid.", "Файлын нэр буруу байна.", "OS"),
    ("Replace or skip files", "Файлыг солих эсвэл алгасах", "OS"),
    ("Are you sure you want to move this file to the Recycle Bin?", "Энэ файлыг хогийн сав руу зөөхдөө итгэлтэй байна уу?", "OS"),
    ("Empty Recycle Bin", "Хогийн савыг хоослох", "OS"),
    ("Your battery is running low.", "Таны батарей дуусаж байна.", "OS"),
    ("Battery saver is on", "Батарей хэмнэгч асаалттай", "OS"),
    ("Update and shut down", "Шинэчлээд унтраах", "OS"),
    ("Update and restart", "Шинэчлээд дахин асаах", "OS"),
    ("Working on updates. Don't turn off your computer.", "Шинэчлэлт хийгдэж байна. Компьютероо бүү унтраа.", "OS"),
    ("Something went wrong", "Алдаа гарлаа", "OS"),
    ("An unexpected error occurred.", "Гэнэтийн алдаа гарлаа.", "OS"),
    ("The application is not responding.", "Програм хариу өгөхгүй байна.", "OS"),
    ("Force Quit", "Хүчээр гаргах", "OS"),
    ("Force Quit Applications", "Програмыг хүчээр хаах", "OS"),
    ("Move to Trash", "Хогийн сав руу зөөх", "OS"),
    ("Empty Trash", "Хогийн савыг хоослох", "OS"),
    ("Show in Finder", "Finder-т харуулах", "OS"),
    ("Get Info", "Мэдээлэл авах", "OS"),
    ("Eject", "Гаргах", "OS"),
    ("The disk was not ejected properly.", "Дискийг зөв гаргаагүй байна.", "OS"),
    ("AirDrop", "AirDrop", "OS"),
    ("Do Not Disturb", "Бүү саад бол", "OS"),
    ("Night Shift", "Шөнийн горим", "OS"),
    ("Screen Recording", "Дэлгэц бичлэг", "OS"),
    ("Full Disk Access", "Дискэнд бүрэн хандах эрх", "OS"),
    ("Sign in", "Нэвтрэх", "OS"),
    ("Sign out", "Гарах", "OS"),
    ("Forgot password?", "Нууц үгээ мартсан уу?", "OS"),
    ("Remember me", "Намайг санах", "OS"),
    ("Learn more", "Дэлгэрэнгүй", "OS"),
    ("Show details", "Дэлгэрэнгүйг харуулах", "OS"),
    ("Hide details", "Дэлгэрэнгүйг нуух", "OS"),
    ("Don't show this again", "Дахин харуулахгүй", "OS"),
    ("Restore Defaults", "Үндсэн утгыг сэргээх", "OS"),
    ("Reset", "Шинээр тохируулах", "OS"),
]

LENS_TOKENS = [
    ("Save (Ctrl+S)", "Хадгалах (Ctrl+S)", "OS"),
    ("Save As... (Ctrl+Shift+S)", "Өөр нэрээр хадгалах... (Ctrl+Shift+S)", "OS"),
    ("Undo (Ctrl+Z)", "Буцаах (Ctrl+Z)", "OS"),
    ("Redo (Ctrl+Y)", "Дахин хийх (Ctrl+Y)", "OS"),
    ("Copy (Ctrl+C)", "Хуулах (Ctrl+C)", "OS"),
    ("Paste (Ctrl+V)", "Буулгах (Ctrl+V)", "OS"),
    ("Cut (Ctrl+X)", "Хайчлах (Ctrl+X)", "OS"),
    ("Select All (Ctrl+A)", "Бүгдийг сонгох (Ctrl+A)", "OS"),
    ("Find (Ctrl+F)", "Хайх (Ctrl+F)", "OS"),
    ("Print (Ctrl+P)", "Хэвлэх (Ctrl+P)", "OS"),
    ("New (Ctrl+N)", "Шинэ (Ctrl+N)", "OS"),
    ("Open (Ctrl+O)", "Нээх (Ctrl+O)", "OS"),
    ("Close Tab (Ctrl+W)", "Таб хаах (Ctrl+W)", "OS"),
    ("Save (Cmd+S)", "Хадгалах (Cmd+S)", "OS"),
    ("Undo (Cmd+Z)", "Буцаах (Cmd+Z)", "OS"),
    ("Redo (Cmd+Shift+Z)", "Дахин хийх (Cmd+Shift+Z)", "OS"),
    ("Copy (Cmd+C)", "Хуулах (Cmd+C)", "OS"),
    ("Paste (Cmd+V)", "Буулгах (Cmd+V)", "OS"),
    ("Quit (Cmd+Q)", "Гарах (Cmd+Q)", "OS"),
    ("Find (Cmd+F)", "Хайх (Cmd+F)", "OS"),
    ("Free Transform (Ctrl+T)", "Чөлөөт хувиргалт (Ctrl+T)", "Photoshop"),
    ("New Layer (Ctrl+Shift+N)", "Шинэ давхарга (Ctrl+Shift+N)", "Photoshop"),
    ("Deselect (Ctrl+D)", "Сонголтыг болих (Ctrl+D)", "Photoshop"),
    ("Inverse (Ctrl+Shift+I)", "Урвуулах (Ctrl+Shift+I)", "Photoshop"),
    ("Merge Down (Ctrl+E)", "Доош нэгтгэх (Ctrl+E)", "Photoshop"),
    ("Save for Web (Ctrl+Alt+Shift+S)", "Вэбэд зориулж хадгалах (Ctrl+Alt+Shift+S)", "Photoshop"),
    ("Command Palette (Ctrl+Shift+P)", "Командын самбар (Ctrl+Shift+P)", "VS Code"),
    ("Quick Open (Ctrl+P)", "Хурдан нээх (Ctrl+P)", "VS Code"),
    ("Toggle Terminal (Ctrl+`)", "Терминал нээх/хаах (Ctrl+`)", "VS Code"),
    ("Format Document (Shift+Alt+F)", "Баримтыг форматлах (Shift+Alt+F)", "VS Code"),
    ("Go to Definition (F12)", "Тодорхойлолт руу очих (F12)", "VS Code"),
    ("Rename Symbol (F2)", "Тэмдэгтийн нэр солих (F2)", "VS Code"),
    ("Toggle Breakpoint (F9)", "Таслах цэг (F9)", "VS Code"),
    ("Start Debugging (F5)", "Дибаг эхлүүлэх (F5)", "VS Code"),
    ("Press Esc to cancel", "Цуцлах бол Esc дарна уу", "OS"),
    ("Press Enter to continue", "Үргэлжлүүлэх бол Enter дарна уу", "OS"),
    ("Press F1 for help", "Тусламж авах бол F1 дарна уу", "OS"),
    ("Use Alt+Tab to switch windows", "Цонх солихдоо Alt+Tab ашиглана уу", "OS"),
    ("Add Keyframe (Ctrl+K)", "Түлхүүр кадр нэмэх (Ctrl+K)", "Premiere Pro"),
    ("Could not open %s", "%s-г нээж чадсангүй", "OS"),
    ("Could not save %s", "%s-г хадгалж чадсангүй", "OS"),
    ("File %s not found", "%s файл олдсонгүй", "OS"),
    ("%s is already open", "%s аль хэдийн нээлттэй байна", "OS"),
    ("Do you want to replace %s?", "%s-г солих уу?", "OS"),
    ("%s has been modified. Save changes?", "%s өөрчлөгдсөн. Өөрчлөлтийг хадгалах уу?", "OS"),
    ("Delete %d items?", "%d зүйлийг устгах уу?", "OS"),
    ("%d files selected", "%d файл сонгосон", "OS"),
    ("%d errors, %d warnings", "%d алдаа, %d анхааруулга", "VS Code"),
    ("Importing %d of %d", "%d / %d импортлож байна", "Premiere Pro"),
    ("Downloading %.1f%%", "%.1f%% татаж байна", "OS"),
    ("Battery: %d%%", "Батарей: %d%%", "OS"),
    ("Zoom: %d%%", "Томруулалт: %d%%", "OS"),
    ("Opacity: %d%%", "Тунгалаг бус байдал: %d%%", "Photoshop"),
    ("Disk usage: %.2f GB", "Дискний хэрэглээ: %.2f GB", "OS"),
    ("Free space: %.1f GB", "Сул зай: %.1f GB", "OS"),
    ("Completed 100%%", "100%% дууссан", "OS"),
    ("{count} items selected", "{count} зүйл сонгосон", "Figma"),
    ("{count} layers", "{count} давхарга", "Photoshop"),
    ("{count} unsaved changes", "{count} хадгалаагүй өөрчлөлт", "VS Code"),
    ("{count} comments", "{count} сэтгэгдэл", "Figma"),
    ("Updated {time} ago", "{time}-н өмнө шинэчилсэн", "Figma"),
    ("Version {version} is available", "{version} хувилбар бэлэн болсон", "OS"),
    ("Welcome, {name}!", "Тавтай морил, {name}!", "OS"),
    ("Replace {old} with {new}?", "{old}-г {new}-р солих уу?", "VS Code"),
    ("{filename} already exists", "{filename} аль хэдийн байна", "OS"),
    ("Page {0} of {1}", "{0} / {1} хуудас", "Word"),
    ("Item {0} of {1}", "{0} / {1} зүйл", "OS"),
    ("Error {0}: {1}", "Алдаа {0}: {1}", "OS"),
    ("Cannot find '{0}'", "'{0}' олдсонгүй", "OS"),
    ("{0} is not a valid value", "{0} нь буруу утга", "Excel"),
    ("Argument {0} is missing", "{0} аргумент дутуу байна", "Excel"),
    ("Line {0}, column {1}", "Мөр {0}, багана {1}", "VS Code"),
    ("Export as .png", ".png болгон экспортлох", "Figma"),
    ("Export as .jpg", ".jpg болгон экспортлох", "Figma"),
    ("Save as .psd", ".psd болгон хадгалах", "Photoshop"),
    ("Save as .dwg", ".dwg болгон хадгалах", "AutoCAD"),
    ("Save as .blend", ".blend болгон хадгалах", "Blender"),
    ("Export to .xlsx", ".xlsx руу экспортлох", "Excel"),
    ("Export as .pdf", ".pdf болгон экспортлох", "OS"),
    ("Import .csv file", ".csv файл импортлох", "Excel"),
    ("Render to .mp4", ".mp4 болгон рендер хийх", "Premiere Pro"),
    ("The file %s could not be saved as .png", "%s файлыг .png болгон хадгалж чадсангүй", "Photoshop"),
    ("Width: 1920 px", "Өргөн: 1920 px", "Photoshop"),
    ("Height: 1080 px", "Өндөр: 1080 px", "Photoshop"),
    ("Resolution: 300 dpi", "Нягтрал: 300 dpi", "Photoshop"),
    ("Length: 25.4 mm", "Урт: 25.4 mm", "AutoCAD"),
    ("Radius: 10 mm", "Радиус: 10 mm", "AutoCAD"),
    ("Angle: 45°", "Өнцөг: 45°", "AutoCAD"),
    ("Duration: 00:01:30", "Үргэлжлэх хугацаа: 00:01:30", "Premiere Pro"),
    ("Frame rate: 29.97 fps", "Кадрын хурд: 29.97 fps", "Premiere Pro"),
    ("Size: 4.2 MB", "Хэмжээ: 4.2 MB", "OS"),
    ("Font size: 12 pt", "Фонтын хэмжээ: 12 pt", "Word"),
    ("Margin: 2.5 cm", "Зах: 2.5 cm", "Word"),
    ("Press Ctrl+S to save %s", "%s-г хадгалах бол Ctrl+S дарна уу", "OS"),
    ("Press Cmd+Z to undo", "Буцаах бол Cmd+Z дарна уу", "OS"),
    ("{count} files could not be copied to %s", "{count} файлыг %s руу хуулж чадсангүй", "OS"),
    ("Replace \"%s\"? ({count} occurrences)", "\"%s\"-г солих уу? ({count} удаа)", "VS Code"),
    ("Exporting {0} of {1} (%.1f%%)", "{0} / {1} экспортлож байна (%.1f%%)", "Premiere Pro"),
]


def build_lens() -> list:
    out = []
    seen = set()
    for en, mn, app in LENS_BASE + LENS_TOKENS:
        key = normalize(en)
        if key in seen:
            continue
        seen.add(key)
        out.append((en, mn, app))
    base_unique = list(out)
    for i, (en, mn, app) in enumerate(base_unique):
        if app == "OS":
            continue
        tpl = "[{app}] {en}" if i % 2 == 0 else "{app} — {en}"
        variant = tpl.format(app=app, en=en)
        key = normalize(variant)
        if key in seen:
            continue
        seen.add(key)
        out.append((variant, mn, app))
    return out

# Held-out evaluation benchmark (40 cases). None of these inputs appear in training.
EVAL_DIVE = [
    ("гугл хром програмыг нээгээрэй", A("open_app", app="Chrome")),
    ("фотошопоо хаачихъя", A("close_app", app="Photoshop")),
    ("ви эс код руугаа шилжчихье", A("switch_app", app="VS Code")),
    ("цонхоо баруун тал руу нь наачих", A("snap_window", side="right")),
    ("дууг нь жаахан нэмээдэх", A("volume_up")),
    ("дэлгэцийнхээ зургийг аваад өгөөч", A("screenshot")),
    ("вайфай холболтоо унтраачихъя", A("wifi_off")),
    ("сая хийсэн үйлдлээ буцаагаадах", A("undo")),
    ("бүгдийг нь сонгоод хуулаарай", S(A("select_all"), A("copy"))),
    ("photoshop дээр шинэ давхарга нэмээдэх", A("new_layer")),
    ("вс код дээрх кодоо цэгцлээдэх", A("format_code")),
    ("интернэтээс монгол ардын дуу хайгаад өгөөч", A("web_search", query="монгол ардын дуу")),
    ("хуудсаа доош нь жаахан гулсуулаач", A("scroll", direction="down")),
    ("хадгалах товчлуур дээр дараарай", A("click", target="хадгалах")),
    ("хром нээчихээд юүтүб рүүгээ орчих", S(A("open_app", app="Chrome"), A("open_url", url="youtube.com"))),
    ("энэ ажлаа хадгалчихаад цонхоо хаагаарай", S(A("save"), A("close_window"))),
    ("эксель дээр доор нь нэг мөр нэмээдэх", A("insert_row")),
    ("дэлгэцийнхээ гэрлийг бууруулаадах", A("brightness_down")),
    ("компьютероо түгжээдэх", A("lock_screen")),
    ("сая хаачихсан табаа эргүүлээд нээ", A("reopen_tab")),
]

EVAL_LENS = [
    ("Layer Comps", "Давхаргын хувилбарууд", []),
    ("Merge Layer Mask", "Давхаргын маскыг нэгтгэх", []),
    ("Export As... (Ctrl+Shift+Alt+W)", "Өөр хэлбэрээр экспортлох... (Ctrl+Shift+Alt+W)", ["Ctrl+Shift+Alt+W"]),
    ("Add Adjustment Layer", "Тохируулгын давхарга нэмэх", []),
    ("Ripple Delete", "Гулсуулж устгах", []),
    ("Lumetri Scopes", "Lumetri хэмжүүрүүд", []),
    ("Could not link media: %s", "Медиаг холбож чадсангүй: %s", ["%s"]),
    ("Create Component (Ctrl+Alt+K)", "Компонент үүсгэх (Ctrl+Alt+K)", ["Ctrl+Alt+K"]),
    ("Specify second corner point:", "Хоёр дахь булангийн цэгийг заана уу:", []),
    ("Object Snap Tracking", "Объектод наалдаж мөрдөх", []),
    ("Length: %.2f mm", "Урт: %.2f mm", ["%.2f"]),
    ("Subdivision Surface Modifier", "Гадаргуу хуваах модификатор", []),
    ("Render {0} frames", "{0} кадр рендер хийх", ["{0}"]),
    ("Stash Changes", "Өөрчлөлтийг түр хадгалах", []),
    ("{count} problems in this file", "Энэ файлд {count} асуудал байна", ["{count}"]),
    ("Go to Symbol in Editor... (Ctrl+Shift+O)", "Засварлагч дахь тэмдэг рүү очих... (Ctrl+Shift+O)", ["Ctrl+Shift+O"]),
    ("PivotChart", "Нэгтгэл диаграм", []),
    ("#NULL!", "#NULL!", ["#NULL!"]),
    ("The file %s is currently in use. Close it and try again.", "%s файлыг одоогоор ашиглаж байна. Хаагаад дахин оролдоно уу.", ["%s"]),
    ("Allow \"{app}\" to access files in your Downloads folder?", "\"{app}\"-д Татсан файлууд хавтас дахь файлуудад хандахыг зөвшөөрөх үү?", ["{app}"]),
]


def chatml(system: str, user: str, assistant=None) -> dict:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return {"messages": msgs}


def build_eval() -> list:
    rows = []
    for i, (utt, exp) in enumerate(EVAL_DIVE, 1):
        rows.append({"id": f"dive-{i:02d}", "product": "rainydive", **chatml(DIVE_SYSTEM, utt), "expected": exp})
    for i, (en, mn, toks) in enumerate(EVAL_LENS, 1):
        req = list(dict.fromkeys(toks + protected_tokens(en)))
        rows.append({"id": f"lens-{i:02d}", "product": "rainylens", **chatml(LENS_SYSTEM, en),
                     "reference": mn, "required_tokens": req})
    return rows



# ---------------------------------------------------------------------------
# Stage v2 additions (original synthetic data written for this project).
# Rainy Lens: professional UI strings for Photoshop, Illustrator, Premiere Pro,
# After Effects, Blender, Figma, AutoCAD, VS Code, Excel, Terminal/CLI and OS dialogs.
# RainyDive: noisy voice commands (ASR typos, fillers, mixed script), multi-step
# chains and unclear/refusal utterances mapped to unknown.
# ---------------------------------------------------------------------------
LENS_V2 = [
    ('Content-Aware Fill', 'Агуулгад тохируулан дүүргэх', 'Photoshop'),
    ('Content-Aware Scale', 'Агуулгад тохируулан хэмжээ өөрчлөх', 'Photoshop'),
    ('Content-Aware Move Tool', 'Агуулгад тохируулан зөөх хэрэгсэл', 'Photoshop'),
    ('Patch Tool', 'Нөхөөсний хэрэгсэл', 'Photoshop'),
    ('Spot Healing Brush Tool', 'Толбо засах бийр', 'Photoshop'),
    ('Healing Brush Tool', 'Засах бийр', 'Photoshop'),
    ('Clone Stamp Tool', 'Хувилагч тамга', 'Photoshop'),
    ('Pattern Stamp Tool', 'Хээний тамга', 'Photoshop'),
    ('Background Eraser Tool', 'Дэвсгэр арилгагч', 'Photoshop'),
    ('Magic Eraser Tool', 'Шидэт арилгагч', 'Photoshop'),
    ('History Brush Tool', 'Түүхийн бийр', 'Photoshop'),
    ('Art History Brush Tool', 'Урлагийн түүхийн бийр', 'Photoshop'),
    ('Mixer Brush Tool', 'Холигч бийр', 'Photoshop'),
    ('Color Replacement Tool', 'Өнгө солих хэрэгсэл', 'Photoshop'),
    ('Quick Selection Tool', 'Хурдан сонголтын хэрэгсэл', 'Photoshop'),
    ('Object Selection Tool', 'Объект сонгох хэрэгсэл', 'Photoshop'),
    ('Magnetic Lasso Tool', 'Соронзон лассо', 'Photoshop'),
    ('Polygonal Lasso Tool', 'Олон өнцөгт лассо', 'Photoshop'),
    ('Elliptical Marquee Tool', 'Зууван хүрээний хэрэгсэл', 'Photoshop'),
    ('Rectangular Marquee Tool', 'Тэгш өнцөгт хүрээний хэрэгсэл', 'Photoshop'),
    ('Single Row Marquee Tool', 'Нэг мөрийн хүрээний хэрэгсэл', 'Photoshop'),
    ('Perspective Crop Tool', 'Перспективээр тайрах хэрэгсэл', 'Photoshop'),
    ('Slice Select Tool', 'Хэсэг сонгох хэрэгсэл', 'Photoshop'),
    ('Slice Tool', 'Хэсэглэх хэрэгсэл', 'Photoshop'),
    ('Frame Tool', 'Хүрээний хэрэгсэл', 'Photoshop'),
    ('Eyedropper Tool', 'Дуслын хэрэгсэл', 'Photoshop'),
    ('Color Sampler Tool', 'Өнгө түүврийн хэрэгсэл', 'Photoshop'),
    ('Ruler Tool', 'Шугамын хэрэгсэл', 'Photoshop'),
    ('Note Tool', 'Тэмдэглэлийн хэрэгсэл', 'Photoshop'),
    ('Count Tool', 'Тоолох хэрэгсэл', 'Photoshop'),
    ('Red Eye Tool', 'Улаан нүд засах хэрэгсэл', 'Photoshop'),
    ('Blur Tool', 'Бүдгэрүүлэх хэрэгсэл', 'Photoshop'),
    ('Sharpen Tool', 'Тодруулах хэрэгсэл', 'Photoshop'),
    ('Smudge Tool', 'Түрхэх хэрэгсэл', 'Photoshop'),
    ('Dodge Tool', 'Гэрэлтүүлэх хэрэгсэл', 'Photoshop'),
    ('Burn Tool', 'Бараантуулах хэрэгсэл', 'Photoshop'),
    ('Sponge Tool', 'Хөвөнгийн хэрэгсэл', 'Photoshop'),
    ('Pen Tool', 'Үзэгний хэрэгсэл', 'Photoshop'),
    ('Freeform Pen Tool', 'Чөлөөт үзэг', 'Photoshop'),
    ('Curvature Pen Tool', 'Муруй үзэг', 'Photoshop'),
    ('Add Anchor Point Tool', 'Зангилаа цэг нэмэх хэрэгсэл', 'Photoshop'),
    ('Delete Anchor Point Tool', 'Зангилаа цэг устгах хэрэгсэл', 'Photoshop'),
    ('Convert Point Tool', 'Цэг хөрвүүлэх хэрэгсэл', 'Photoshop'),
    ('Path Selection Tool', 'Зам сонгох хэрэгсэл', 'Photoshop'),
    ('Direct Selection Tool', 'Шууд сонголтын хэрэгсэл', 'Photoshop'),
    ('Horizontal Type Tool', 'Хэвтээ бичвэрийн хэрэгсэл', 'Photoshop'),
    ('Vertical Type Tool', 'Босоо бичвэрийн хэрэгсэл', 'Photoshop'),
    ('Rounded Rectangle Tool', 'Бөөрөнхий булантай тэгш өнцөгтийн хэрэгсэл', 'Photoshop'),
    ('Custom Shape Tool', 'Тусгай дүрсний хэрэгсэл', 'Photoshop'),
    ('Gradient Tool', 'Градиент хэрэгсэл', 'Photoshop'),
    ('Paint Bucket Tool', 'Будаг асгах хэрэгсэл', 'Photoshop'),
    ('Rotate View Tool', 'Харагдац эргүүлэх хэрэгсэл', 'Photoshop'),
    ('Hand Tool', 'Гарын хэрэгсэл', 'Photoshop'),
    ('Zoom Tool', 'Томруулах хэрэгсэл', 'Photoshop'),
    ('Refine Edge', 'Ирмэгийг нарийвчлах', 'Photoshop'),
    ('Select and Mask', 'Сонгоод масклах', 'Photoshop'),
    ('Color Range', 'Өнгөний хүрээ', 'Photoshop'),
    ('Focus Area', 'Фокусын хэсэг', 'Photoshop'),
    ('Grow Selection', 'Сонголтыг өргөтгөх', 'Photoshop'),
    ('Similar Layers', 'Төстэй давхаргууд', 'Photoshop'),
    ('Modify Selection', 'Сонголтыг өөрчлөх', 'Photoshop'),
    ('Expand Selection', 'Сонголтыг тэлэх', 'Photoshop'),
    ('Contract Selection', 'Сонголтыг хумих', 'Photoshop'),
    ('Feather Selection', 'Сонголтын ирмэгийг зөөлрүүлэх', 'Photoshop'),
    ('Smooth Selection', 'Сонголтыг жигдрүүлэх', 'Photoshop'),
    ('Border Selection', 'Сонголтын хүрээ', 'Photoshop'),
    ('Save Selection', 'Сонголтыг хадгалах', 'Photoshop'),
    ('Load Selection', 'Сонголтыг ачаалах', 'Photoshop'),
    ('Transform Selection', 'Сонголтыг хувиргах', 'Photoshop'),
    ('Reselect', 'Дахин сонгох', 'Photoshop'),
    ('Puppet Warp', 'Хүүхэлдэйн мушгилт', 'Photoshop'),
    ('Perspective Warp', 'Перспектив мушгилт', 'Photoshop'),
    ('Warp Text', 'Бичвэрийг мушгих', 'Photoshop'),
    ('Rotate 90° Clockwise', 'Цагийн зүүний дагуу 90° эргүүлэх', 'Photoshop'),
    ('Rotate 90° Counter Clockwise', 'Цагийн зүүний эсрэг 90° эргүүлэх', 'Photoshop'),
    ('Flip Horizontal', 'Хэвтээгээр тусгах', 'Photoshop'),
    ('Flip Vertical', 'Босоогоор тусгах', 'Photoshop'),
    ('Skew', 'Налуулах', 'Photoshop'),
    ('Distort', 'Гажуудуулах', 'Photoshop'),
    ('Image Rotation', 'Зургийг эргүүлэх', 'Photoshop'),
    ('Image Size', 'Зургийн хэмжээ', 'Photoshop'),
    ('Trim', 'Захыг тайрах', 'Photoshop'),
    ('Reveal All', 'Бүгдийг харуулах', 'Photoshop'),
    ('Crop to Selection', 'Сонголтоор тайрах', 'Photoshop'),
    ('Auto Tone', 'Өнгийг автоматаар тохируулах', 'Photoshop'),
    ('Auto Contrast', 'Ялгаралыг автоматаар тохируулах', 'Photoshop'),
    ('Auto Color', 'Өнгийг автоматаар засах', 'Photoshop'),
    ('Brightness/Contrast', 'Гэрэлтэлт/Ялгарал', 'Photoshop'),
    ('Levels', 'Түвшин', 'Photoshop'),
    ('Curves', 'Муруй', 'Photoshop'),
    ('Exposure', 'Экспозици', 'Photoshop'),
    ('Vibrance', 'Өнгөний эрч', 'Photoshop'),
    ('Hue/Saturation', 'Өнгө/Ханалт', 'Photoshop'),
    ('Color Balance', 'Өнгөний тэнцвэр', 'Photoshop'),
    ('Black & White', 'Хар цагаан', 'Photoshop'),
    ('Photo Filter', 'Зургийн шүүлтүүр', 'Photoshop'),
    ('Channel Mixer', 'Суваг холигч', 'Photoshop'),
    ('Color Lookup', 'Өнгөний лавлах', 'Photoshop'),
    ('Invert', 'Урвуу өнгө', 'Photoshop'),
    ('Posterize', 'Өнгө цөөлөх', 'Photoshop'),
    ('Threshold', 'Босго', 'Photoshop'),
    ('Gradient Map', 'Градиент зураглал', 'Photoshop'),
    ('Selective Color', 'Сонгомол өнгө', 'Photoshop'),
    ('Shadows/Highlights', 'Сүүдэр/Гэрэлтэй хэсэг', 'Photoshop'),
    ('HDR Toning', 'HDR өнгө тохируулга', 'Photoshop'),
    ('Desaturate', 'Өнгөгүй болгох', 'Photoshop'),
    ('Match Color', 'Өнгийг тааруулах', 'Photoshop'),
    ('Replace Color', 'Өнгө солих', 'Photoshop'),
    ('Equalize', 'Тэнцвэржүүлэх', 'Photoshop'),
    ('Filter Gallery', 'Шүүлтүүрийн цуглуулга', 'Photoshop'),
    ('Adaptive Wide Angle', 'Өргөн өнцгийн тохируулга', 'Photoshop'),
    ('Lens Correction', 'Линзний засвар', 'Photoshop'),
    ('Liquify', 'Шингэрүүлэх', 'Photoshop'),
    ('Vanishing Point', 'Нийлэх цэг', 'Photoshop'),
    ('Camera Raw Filter', 'Camera Raw шүүлтүүр', 'Photoshop'),
    ('Neural Filters', 'Нейрон шүүлтүүрүүд', 'Photoshop'),
    ('Smart Sharpen', 'Ухаалаг тодруулга', 'Photoshop'),
    ('Unsharp Mask', 'Тод бус маск', 'Photoshop'),
    ('Shake Reduction', 'Чичиргээ багасгах', 'Photoshop'),
    ('Gaussian Blur', 'Гауссын бүдэгрэл', 'Photoshop'),
    ('Motion Blur', 'Хөдөлгөөний бүдэгрэл', 'Photoshop'),
    ('Radial Blur', 'Радиал бүдэгрэл', 'Photoshop'),
    ('Surface Blur', 'Гадаргуугийн бүдэгрэл', 'Photoshop'),
    ('Lens Blur', 'Линзний бүдэгрэл', 'Photoshop'),
    ('Smart Blur', 'Ухаалаг бүдэгрэл', 'Photoshop'),
    ('Add Noise', 'Шуугиан нэмэх', 'Photoshop'),
    ('Reduce Noise', 'Шуугиан багасгах', 'Photoshop'),
    ('Median', 'Медиан', 'Photoshop'),
    ('Dust & Scratches', 'Тоос ба зураас', 'Photoshop'),
    ('High Pass', 'Өндөр давтамж', 'Photoshop'),
    ('Oil Paint', 'Тосон будаг', 'Photoshop'),
    ('Layer Style', 'Давхаргын загвар', 'Photoshop'),
    ('Blending Options', 'Холих тохиргоо', 'Photoshop'),
    ('Drop Shadow', 'Тусах сүүдэр', 'Photoshop'),
    ('Inner Shadow', 'Дотоод сүүдэр', 'Photoshop'),
    ('Outer Glow', 'Гадна гэрэлтэлт', 'Photoshop'),
    ('Inner Glow', 'Дотоод гэрэлтэлт', 'Photoshop'),
    ('Bevel & Emboss', 'Налуу ба товойлголт', 'Photoshop'),
    ('Satin', 'Торго', 'Photoshop'),
    ('Color Overlay', 'Өнгөн бүрхүүл', 'Photoshop'),
    ('Gradient Overlay', 'Градиент бүрхүүл', 'Photoshop'),
    ('Pattern Overlay', 'Хээн бүрхүүл', 'Photoshop'),
    ('Stroke', 'Хүрээ зураас', 'Photoshop'),
    ('Copy Layer Style', 'Давхаргын загварыг хуулах', 'Photoshop'),
    ('Paste Layer Style', 'Давхаргын загварыг буулгах', 'Photoshop'),
    ('Clear Layer Style', 'Давхаргын загварыг арилгах', 'Photoshop'),
    ('Smart Object', 'Ухаалаг объект', 'Photoshop'),
    ('Convert to Smart Object', 'Ухаалаг объект болгох', 'Photoshop'),
    ('Rasterize Layer', 'Давхаргыг растер болгох', 'Photoshop'),
    ('Rasterize Type', 'Бичвэрийг растер болгох', 'Photoshop'),
    ('Group Layers', 'Давхаргуудыг бүлэглэх', 'Photoshop'),
    ('Ungroup Layers', 'Давхаргын бүлгийг задлах', 'Photoshop'),
    ('Merge Visible', 'Харагдах давхаргуудыг нэгтгэх', 'Photoshop'),
    ('Flatten Image', 'Зургийг хавтгайруулах', 'Photoshop'),
    ('Link Layers', 'Давхаргуудыг холбох', 'Photoshop'),
    ('Lock Layers', 'Давхаргуудыг түгжих', 'Photoshop'),
    ('Align Layers', 'Давхаргуудыг зэрэгцүүлэх', 'Photoshop'),
    ('Distribute Layers', 'Давхаргуудыг жигд тараах', 'Photoshop'),
    ('Layer from Background', 'Дэвсгэрээс давхарга үүсгэх', 'Photoshop'),
    ('Background from Layer', 'Давхаргаас дэвсгэр үүсгэх', 'Photoshop'),
    ('Vector Mask', 'Вектор маск', 'Photoshop'),
    ('Disable Layer Mask', 'Давхаргын маскыг идэвхгүй болгох', 'Photoshop'),
    ('Apply Layer Mask', 'Давхаргын маскыг хэрэглэх', 'Photoshop'),
    ('Delete Layer Mask', 'Давхаргын маскыг устгах', 'Photoshop'),
    ('Create Clipping Mask', 'Хязгаарлах маск үүсгэх', 'Photoshop'),
    ('Release Clipping Mask', 'Хязгаарлах маскыг цуцлах', 'Photoshop'),
    ('Fill Layer', 'Дүүргэлтийн давхарга', 'Photoshop'),
    ('Solid Color', 'Нэг өнгө', 'Photoshop'),
    ('Artboards', 'Ажлын самбарууд', 'Photoshop'),
    ('New Artboard', 'Шинэ ажлын самбар', 'Photoshop'),
    ('Channels', 'Сувгууд', 'Photoshop'),
    ('Alpha Channel', 'Альфа суваг', 'Photoshop'),
    ('Histogram', 'Гистограм', 'Photoshop'),
    ('Navigator', 'Чиглүүлэгч', 'Photoshop'),
    ('Swatches', 'Өнгөний дээж', 'Photoshop'),
    ('Brushes', 'Бийрүүд', 'Photoshop'),
    ('Brush Settings', 'Бийрийн тохиргоо', 'Photoshop'),
    ('Brush Presets', 'Бийрийн бэлэн тохиргоо', 'Photoshop'),
    ('Character', 'Тэмдэгт', 'Photoshop'),
    ('Paragraph', 'Догол мөр', 'Photoshop'),
    ('Glyphs', 'Глифүүд', 'Photoshop'),
    ('Timeline', 'Цагийн шугам', 'Photoshop'),
    ('History', 'Түүх', 'Photoshop'),
    ('Actions', 'Үйлдлүүд', 'Photoshop'),
    ('Record Action', 'Үйлдэл бичих', 'Photoshop'),
    ('Play Action', 'Үйлдэл ажиллуулах', 'Photoshop'),
    ('Batch', 'Багц боловсруулалт', 'Photoshop'),
    ('Image Processor', 'Зураг боловсруулагч', 'Photoshop'),
    ('Photomerge', 'Зураг нэгтгэх', 'Photoshop'),
    ('Contact Sheet', 'Холбоо барих хуудас', 'Photoshop'),
    ('Scripts', 'Скриптүүд', 'Photoshop'),
    ('Place Embedded', 'Шигтгэж байрлуулах', 'Photoshop'),
    ('Place Linked', 'Холбож байрлуулах', 'Photoshop'),
    ('Export As', 'Өөр хэлбэрээр экспортлох', 'Photoshop'),
    ('Quick Export as PNG', 'PNG болгон хурдан экспортлох', 'Photoshop'),
    ('Generate Image Assets', 'Зургийн нөөц үүсгэх', 'Photoshop'),
    ('Save a Copy', 'Хувилбар хадгалах', 'Photoshop'),
    ('Purge', 'Санах ой цэвэрлэх', 'Photoshop'),
    ('Snap To', 'Наалдуулах', 'Photoshop'),
    ('Show Guides', 'Чиглүүлэгч шугам харуулах', 'Photoshop'),
    ('Lock Guides', 'Чиглүүлэгч шугамыг түгжих', 'Photoshop'),
    ('Clear Guides', 'Чиглүүлэгч шугамыг арилгах', 'Photoshop'),
    ('New Guide', 'Шинэ чиглүүлэгч шугам', 'Photoshop'),
    ('Show Grid', 'Тор харуулах', 'Photoshop'),
    ('Pixel Grid', 'Пикселийн тор', 'Photoshop'),
    ('Screen Mode', 'Дэлгэцийн горим', 'Photoshop'),
    ('Full Screen Mode', 'Бүтэн дэлгэцийн горим', 'Photoshop'),
    ('Fit on Screen', 'Дэлгэцэд багтаах', 'Photoshop'),
    ('Actual Pixels', 'Бодит пиксел', 'Photoshop'),
    ('Print Size', 'Хэвлэх хэмжээ', 'Photoshop'),
    ('Gamut Warning', 'Өнгөний хүрээний анхааруулга', 'Photoshop'),
    ('Proof Colors', 'Хэвлэлийн өнгийг урьдчилан харах', 'Photoshop'),
    ('Assign Profile', 'Профайл оноох', 'Photoshop'),
    ('Convert to Profile', 'Профайл руу хөрвүүлэх', 'Photoshop'),
    ('Color Settings', 'Өнгөний тохиргоо', 'Photoshop'),
    ('Preferences', 'Тохиргоо', 'Photoshop'),
    ('Performance', 'Гүйцэтгэл', 'Photoshop'),
    ('Scratch Disks', 'Түр хадгалах диск', 'Photoshop'),
    ('Could not complete the command because of a disk error.', 'Дискний алдааны улмаас командыг гүйцэтгэж чадсангүй.', 'Photoshop'),
    ('Could not complete your request because there is not enough memory (RAM).', 'Санах ой (RAM) хүрэлцэхгүй тул хүсэлтийг гүйцэтгэж чадсангүй.', 'Photoshop'),
    ('Could not complete the {0} command because the selected area is empty.', 'Сонгосон хэсэг хоосон тул {0} командыг гүйцэтгэж чадсангүй.', 'Photoshop'),
    ('The selected layer is locked.', 'Сонгосон давхарга түгжигдсэн байна.', 'Photoshop'),
    ('Could not use the move tool because the layer is locked.', 'Давхарга түгжигдсэн тул зөөх хэрэгслийг ашиглаж чадсангүй.', 'Photoshop'),
    ('The document "%s" has unsaved changes.', '"%s" баримт хадгалаагүй өөрчлөлттэй байна.', 'Photoshop'),
    ('Save changes to the Adobe Photoshop document "%s" before closing?', 'Хаахын өмнө "%s" Photoshop баримтын өөрчлөлтийг хадгалах уу?', 'Photoshop'),
    ('This file is too large to save in the Photoshop format.', 'Энэ файл Photoshop форматаар хадгалахад хэт том байна.', 'Photoshop'),
    ('The font "%s" is missing. Substituted fonts will be used.', '"%s" фонт олдсонгүй. Орлуулах фонт ашиглана.', 'Photoshop'),
    ('Missing fonts: {count}', 'Олдоогүй фонт: {count}', 'Photoshop'),
    ('Updating fonts...', 'Фонтыг шинэчилж байна...', 'Photoshop'),
    ('Generating preview...', 'Урьдчилан харахыг үүсгэж байна...', 'Photoshop'),
    ('Reading layers...', 'Давхаргуудыг уншиж байна...', 'Photoshop'),
    ('Saving %d%%', '%d%% хадгалж байна', 'Photoshop'),
    ('Doc: %.1fM/%.1fM', 'Баримт: %.1fM/%.1fM', 'Photoshop'),
    ('Layer %d', 'Давхарга %d', 'Photoshop'),
    ('{count} hidden layers', '{count} нуусан давхарга', 'Photoshop'),
    ('Zoom In (Ctrl++)', 'Томруулах (Ctrl++)', 'Photoshop'),
    ('Zoom Out (Ctrl+-)', 'Жижигрүүлэх (Ctrl+-)', 'Photoshop'),
    ('Fit on Screen (Ctrl+0)', 'Дэлгэцэд багтаах (Ctrl+0)', 'Photoshop'),
    ('Actual Pixels (Ctrl+1)', 'Бодит пиксел (Ctrl+1)', 'Photoshop'),
    ('Free Transform (Cmd+T)', 'Чөлөөт хувиргалт (Cmd+T)', 'Photoshop'),
    ('New Layer (Cmd+Shift+N)', 'Шинэ давхарга (Cmd+Shift+N)', 'Photoshop'),
    ('Merge Layers (Ctrl+E)', 'Давхаргуудыг нэгтгэх (Ctrl+E)', 'Photoshop'),
    ('Group Layers (Ctrl+G)', 'Давхаргуудыг бүлэглэх (Ctrl+G)', 'Photoshop'),
    ('Levels (Ctrl+L)', 'Түвшин (Ctrl+L)', 'Photoshop'),
    ('Curves (Ctrl+M)', 'Муруй (Ctrl+M)', 'Photoshop'),
    ('Hue/Saturation (Ctrl+U)', 'Өнгө/Ханалт (Ctrl+U)', 'Photoshop'),
    ('Color Balance (Ctrl+B)', 'Өнгөний тэнцвэр (Ctrl+B)', 'Photoshop'),
    ('Desaturate (Ctrl+Shift+U)', 'Өнгөгүй болгох (Ctrl+Shift+U)', 'Photoshop'),
    ('Invert (Ctrl+I)', 'Урвуу өнгө (Ctrl+I)', 'Photoshop'),
    ('Image Size (Ctrl+Alt+I)', 'Зургийн хэмжээ (Ctrl+Alt+I)', 'Photoshop'),
    ('Canvas Size (Ctrl+Alt+C)', 'Зургийн талбайн хэмжээ (Ctrl+Alt+C)', 'Photoshop'),
    ('Select and Mask (Ctrl+Alt+R)', 'Сонгоод масклах (Ctrl+Alt+R)', 'Photoshop'),
    ('Content-Aware Fill (Shift+F5)', 'Агуулгад тохируулан дүүргэх (Shift+F5)', 'Photoshop'),
    ('Fill (Shift+F5)', 'Дүүргэх (Shift+F5)', 'Photoshop'),
    ('Liquify (Ctrl+Shift+X)', 'Шингэрүүлэх (Ctrl+Shift+X)', 'Photoshop'),
    ('Step Backward (Ctrl+Alt+Z)', 'Нэг алхам буцаах (Ctrl+Alt+Z)', 'Photoshop'),
    ('Paste in Place (Ctrl+Shift+V)', 'Байранд нь буулгах (Ctrl+Shift+V)', 'Photoshop'),
    ('Copy Merged (Ctrl+Shift+C)', 'Нэгтгэж хуулах (Ctrl+Shift+C)', 'Photoshop'),
    ('Export As... (Cmd+Opt+Shift+W)', 'Өөр хэлбэрээр экспортлох... (Cmd+Opt+Shift+W)', 'Photoshop'),
    ('Save for Web (Legacy)... (Cmd+Opt+Shift+S)', 'Вэбэд зориулж хадгалах (хуучин)... (Cmd+Opt+Shift+S)', 'Photoshop'),
    ('Artboard Tool', 'Ажлын самбарын хэрэгсэл', 'Illustrator'),
    ('Width Tool', 'Өргөний хэрэгсэл', 'Illustrator'),
    ('Shape Builder Tool', 'Дүрс бүтээгч хэрэгсэл', 'Illustrator'),
    ('Live Paint Bucket', 'Амьд будгийн хувин', 'Illustrator'),
    ('Live Paint Selection', 'Амьд будгийн сонголт', 'Illustrator'),
    ('Blob Brush Tool', 'Толбо бийр', 'Illustrator'),
    ('Pencil Tool', 'Харандааны хэрэгсэл', 'Illustrator'),
    ('Smooth Tool', 'Жигдрүүлэх хэрэгсэл', 'Illustrator'),
    ('Eraser Tool', 'Арилгагч хэрэгсэл', 'Illustrator'),
    ('Scissors Tool', 'Хайчны хэрэгсэл', 'Illustrator'),
    ('Knife Tool', 'Хутганы хэрэгсэл', 'Illustrator'),
    ('Rotate Tool', 'Эргүүлэх хэрэгсэл', 'Illustrator'),
    ('Reflect Tool', 'Тусгах хэрэгсэл', 'Illustrator'),
    ('Scale Tool', 'Хэмжээ өөрчлөх хэрэгсэл', 'Illustrator'),
    ('Shear Tool', 'Хэлбийлгэх хэрэгсэл', 'Illustrator'),
    ('Mesh Tool', 'Торон хэрэгсэл', 'Illustrator'),
    ('Blend Tool', 'Шилжилтийн хэрэгсэл', 'Illustrator'),
    ('Symbol Sprayer Tool', 'Тэмдэг цацагч хэрэгсэл', 'Illustrator'),
    ('Column Graph Tool', 'Баганан графикийн хэрэгсэл', 'Illustrator'),
    ('Area Type Tool', 'Талбайн бичвэрийн хэрэгсэл', 'Illustrator'),
    ('Type on a Path Tool', 'Замын дагуух бичвэрийн хэрэгсэл', 'Illustrator'),
    ('Pathfinder', 'Зам нэгтгэгч', 'Illustrator'),
    ('Unite', 'Нэгтгэх', 'Illustrator'),
    ('Minus Front', 'Урд талыг хасах', 'Illustrator'),
    ('Intersect', 'Огтлолцол', 'Illustrator'),
    ('Exclude', 'Хасах', 'Illustrator'),
    ('Divide', 'Хуваах', 'Illustrator'),
    ('Trim Paths', 'Замын илүүдлийг тайрах', 'Illustrator'),
    ('Outline', 'Хүрээлэл', 'Illustrator'),
    ('Expand Appearance', 'Харагдах байдлыг задлах', 'Illustrator'),
    ('Expand', 'Задлах', 'Illustrator'),
    ('Clipping Mask', 'Хязгаарлах маск', 'Illustrator'),
    ('Make Clipping Mask', 'Хязгаарлах маск үүсгэх', 'Illustrator'),
    ('Release Clipping Mask', 'Хязгаарлах маскыг цуцлах', 'Illustrator'),
    ('Compound Path', 'Нийлмэл зам', 'Illustrator'),
    ('Make Compound Path', 'Нийлмэл зам үүсгэх', 'Illustrator'),
    ('Join', 'Холбох', 'Illustrator'),
    ('Average', 'Дундажлах', 'Illustrator'),
    ('Simplify', 'Хялбарчлах', 'Illustrator'),
    ('Offset Path', 'Замыг зэрэгцүүлэн хуулах', 'Illustrator'),
    ('Outline Stroke', 'Зураасыг хүрээ болгох', 'Illustrator'),
    ('Create Outlines', 'Бичвэрийг хүрээ болгох', 'Illustrator'),
    ('Envelope Distort', 'Дугтуйн гажуудал', 'Illustrator'),
    ('Make with Warp', 'Мушгилтаар үүсгэх', 'Illustrator'),
    ('Image Trace', 'Зураг мөрдөх', 'Illustrator'),
    ('Live Trace', 'Амьд мөрдөлт', 'Illustrator'),
    ('Recolor Artwork', 'Зургийн өнгийг өөрчлөх', 'Illustrator'),
    ('Artboards', 'Ажлын самбарууд', 'Illustrator'),
    ('Fit Artboard to Artwork Bounds', 'Ажлын самбарыг зурагт тааруулах', 'Illustrator'),
    ('Rearrange Artboards', 'Ажлын самбаруудыг дахин байрлуулах', 'Illustrator'),
    ('Symbols', 'Тэмдгүүд', 'Illustrator'),
    ('Graphic Styles', 'График загварууд', 'Illustrator'),
    ('Appearance', 'Харагдах байдал', 'Illustrator'),
    ('Stroke Weight', 'Зураасны зузаан', 'Illustrator'),
    ('Dashed Line', 'Тасархай шугам', 'Illustrator'),
    ('Align Stroke to Center', 'Зураасыг төвд зэрэгцүүлэх', 'Illustrator'),
    ('Gradient', 'Градиент', 'Illustrator'),
    ('Transparency', 'Тунгалаг байдал', 'Illustrator'),
    ('Swatches', 'Өнгөний дээж', 'Illustrator'),
    ('Color Guide', 'Өнгөний хөтөч', 'Illustrator'),
    ('Document Setup', 'Баримтын тохиргоо', 'Illustrator'),
    ('Save for Web (Legacy)', 'Вэбэд зориулж хадгалах (хуучин)', 'Illustrator'),
    ('Export for Screens', 'Дэлгэцэд зориулж экспортлох', 'Illustrator'),
    ('Package', 'Багцлах', 'Illustrator'),
    ('Links', 'Холбоосууд', 'Illustrator'),
    ('Embed Image', 'Зургийг шигтгэх', 'Illustrator'),
    ('Relink', 'Дахин холбох', 'Illustrator'),
    ('Missing link: %s', 'Холбоос олдсонгүй: %s', 'Illustrator'),
    ('The file "%s" contains fonts that are not available.', '"%s" файлд байхгүй фонт байна.', 'Illustrator'),
    ('Outline Mode (Ctrl+Y)', 'Хүрээллийн горим (Ctrl+Y)', 'Illustrator'),
    ('Group (Ctrl+G)', 'Бүлэглэх (Ctrl+G)', 'Illustrator'),
    ('Ungroup (Ctrl+Shift+G)', 'Бүлгийг задлах (Ctrl+Shift+G)', 'Illustrator'),
    ('Make Clipping Mask (Ctrl+7)', 'Хязгаарлах маск үүсгэх (Ctrl+7)', 'Illustrator'),
    ('Create Outlines (Ctrl+Shift+O)', 'Бичвэрийг хүрээ болгох (Ctrl+Shift+O)', 'Illustrator'),
    ('Lock Selection (Cmd+2)', 'Сонголтыг түгжих (Cmd+2)', 'Illustrator'),
    ('Hide Selection (Cmd+3)', 'Сонголтыг нуух (Cmd+3)', 'Illustrator'),
    ('Paste in Front (Ctrl+F)', 'Урд нь буулгах (Ctrl+F)', 'Illustrator'),
    ('Paste in Back (Ctrl+B)', 'Ард нь буулгах (Ctrl+B)', 'Illustrator'),
    ('Repeat Transform (Ctrl+D)', 'Хувиргалтыг давтах (Ctrl+D)', 'Illustrator'),
    ('Source Monitor', 'Эх монитор', 'Premiere Pro'),
    ('Project Panel', 'Төслийн самбар', 'Premiere Pro'),
    ('Effect Controls', 'Эффектийн удирдлага', 'Premiere Pro'),
    ('Effects Panel', 'Эффектийн самбар', 'Premiere Pro'),
    ('Audio Track Mixer', 'Дууны замын холигч', 'Premiere Pro'),
    ('Audio Clip Mixer', 'Дууны клипийн холигч', 'Premiere Pro'),
    ('Essential Sound', 'Үндсэн дуу', 'Premiere Pro'),
    ('Essential Graphics', 'Үндсэн график', 'Premiere Pro'),
    ('Lumetri Color', 'Lumetri өнгө', 'Premiere Pro'),
    ('Media Browser', 'Медиа хөтөч', 'Premiere Pro'),
    ('Markers Panel', 'Тэмдэглэгээний самбар', 'Premiere Pro'),
    ('History Panel', 'Түүхийн самбар', 'Premiere Pro'),
    ('Info Panel', 'Мэдээллийн самбар', 'Premiere Pro'),
    ('Captions', 'Хадмал', 'Premiere Pro'),
    ('Create Captions', 'Хадмал үүсгэх', 'Premiere Pro'),
    ('Import Captions', 'Хадмал импортлох', 'Premiere Pro'),
    ('Export Captions', 'Хадмал экспортлох', 'Premiere Pro'),
    ('Transcribe Sequence', 'Дарааллыг текст болгох', 'Premiere Pro'),
    ('Sequence Settings', 'Дарааллын тохиргоо', 'Premiere Pro'),
    ('New Sequence', 'Шинэ дараалал', 'Premiere Pro'),
    ('Sequence from Clip', 'Клипээс дараалал үүсгэх', 'Premiere Pro'),
    ('Nest Sequence', 'Дарааллыг үүрлэх', 'Premiere Pro'),
    ('Render In to Out', 'Эхлэлээс төгсгөл хүртэл рендер хийх', 'Premiere Pro'),
    ('Render Selection', 'Сонголтыг рендер хийх', 'Premiere Pro'),
    ('Render Audio', 'Дууг рендер хийх', 'Premiere Pro'),
    ('Delete Render Files', 'Рендер файлуудыг устгах', 'Premiere Pro'),
    ('Work Area', 'Ажлын хэсэг', 'Premiere Pro'),
    ('Set In Point', 'Эхлэх цэг тавих', 'Premiere Pro'),
    ('Set Out Point', 'Дуусах цэг тавих', 'Premiere Pro'),
    ('Clear In Point', 'Эхлэх цэгийг арилгах', 'Premiere Pro'),
    ('Clear Out Point', 'Дуусах цэгийг арилгах', 'Premiere Pro'),
    ('Mark Clip', 'Клипийг тэмдэглэх', 'Premiere Pro'),
    ('Go to In Point', 'Эхлэх цэг рүү очих', 'Premiere Pro'),
    ('Go to Out Point', 'Дуусах цэг рүү очих', 'Premiere Pro'),
    ('Add Marker', 'Тэмдэглэгээ нэмэх', 'Premiere Pro'),
    ('Next Marker', 'Дараагийн тэмдэглэгээ', 'Premiere Pro'),
    ('Previous Marker', 'Өмнөх тэмдэглэгээ', 'Premiere Pro'),
    ('Clear All Markers', 'Бүх тэмдэглэгээг арилгах', 'Premiere Pro'),
    ('Razor Tool', 'Хутганы хэрэгсэл', 'Premiere Pro'),
    ('Ripple Edit Tool', 'Гулсуулах засварын хэрэгсэл', 'Premiere Pro'),
    ('Rolling Edit Tool', 'Өнхрүүлэх засварын хэрэгсэл', 'Premiere Pro'),
    ('Rate Stretch Tool', 'Хурд сунгах хэрэгсэл', 'Premiere Pro'),
    ('Slip Tool', 'Гулсуулах хэрэгсэл', 'Premiere Pro'),
    ('Slide Tool', 'Шилжүүлэх хэрэгсэл', 'Premiere Pro'),
    ('Track Select Forward Tool', 'Замын дараагийн хэсгийг сонгох хэрэгсэл', 'Premiere Pro'),
    ('Pen Tool', 'Үзэгний хэрэгсэл', 'Premiere Pro'),
    ('Selection Tool', 'Сонголтын хэрэгсэл', 'Premiere Pro'),
    ('Insert', 'Оруулах', 'Premiere Pro'),
    ('Overwrite', 'Дарж бичих', 'Premiere Pro'),
    ('Lift', 'Өргөж авах', 'Premiere Pro'),
    ('Extract', 'Гаргаж авах', 'Premiere Pro'),
    ('Ripple Trim', 'Гулсуулж тайрах', 'Premiere Pro'),
    ('Extend Edit', 'Засварыг сунгах', 'Premiere Pro'),
    ('Add Edit', 'Зүсэлт нэмэх', 'Premiere Pro'),
    ('Add Edit to All Tracks', 'Бүх замд зүсэлт нэмэх', 'Premiere Pro'),
    ('Speed/Duration', 'Хурд/Үргэлжлэх хугацаа', 'Premiere Pro'),
    ('Time Remapping', 'Цагийн дахин зураглал', 'Premiere Pro'),
    ('Frame Hold', 'Кадр барих', 'Premiere Pro'),
    ('Reverse Speed', 'Урвуу хурд', 'Premiere Pro'),
    ('Optical Flow', 'Оптик урсгал', 'Premiere Pro'),
    ('Frame Blend', 'Кадр холих', 'Premiere Pro'),
    ('Link', 'Холбох', 'Premiere Pro'),
    ('Unlink', 'Холбоосыг салгах', 'Premiere Pro'),
    ('Group', 'Бүлэглэх', 'Premiere Pro'),
    ('Ungroup', 'Бүлгийг задлах', 'Premiere Pro'),
    ('Enable', 'Идэвхжүүлэх', 'Premiere Pro'),
    ('Disable Clip', 'Клипийг идэвхгүй болгох', 'Premiere Pro'),
    ('Synchronize', 'Синхрончлох', 'Premiere Pro'),
    ('Merge Clips', 'Клипүүдийг нэгтгэх', 'Premiere Pro'),
    ('Multicam', 'Олон камер', 'Premiere Pro'),
    ('Create Multi-Camera Source Sequence', 'Олон камерын эх дараалал үүсгэх', 'Premiere Pro'),
    ('Proxy', 'Прокси', 'Premiere Pro'),
    ('Create Proxies', 'Прокси үүсгэх', 'Premiere Pro'),
    ('Attach Proxies', 'Прокси холбох', 'Premiere Pro'),
    ('Toggle Proxies', 'Прокси асаах/унтраах', 'Premiere Pro'),
    ('Relink Media', 'Медиаг дахин холбох', 'Premiere Pro'),
    ('Make Offline', 'Офлайн болгох', 'Premiere Pro'),
    ('Media Offline', 'Медиа офлайн', 'Premiere Pro'),
    ('Replace Footage', 'Бичлэгийг солих', 'Premiere Pro'),
    ('Interpret Footage', 'Бичлэгийг тайлбарлах', 'Premiere Pro'),
    ('Modify Audio Channels', 'Дууны сувгийг өөрчлөх', 'Premiere Pro'),
    ('Audio Gain', 'Дууны өсгөлт', 'Premiere Pro'),
    ('Normalize Audio', 'Дууг жигдрүүлэх', 'Premiere Pro'),
    ('Audio Transitions', 'Дууны шилжилт', 'Premiere Pro'),
    ('Video Transitions', 'Видео шилжилт', 'Premiere Pro'),
    ('Apply Default Transition', 'Үндсэн шилжилтийг хэрэглэх', 'Premiere Pro'),
    ('Cross Dissolve', 'Зөрүүлж уусгах', 'Premiere Pro'),
    ('Dip to Black', 'Хар руу бүдгэрэх', 'Premiere Pro'),
    ('Dip to White', 'Цагаан руу бүдгэрэх', 'Premiere Pro'),
    ('Constant Power', 'Тогтмол чадал', 'Premiere Pro'),
    ('Warp Stabilizer', 'Мушгилт тогтворжуулагч', 'Premiere Pro'),
    ('Ultra Key', 'Ultra түлхүүр', 'Premiere Pro'),
    ('Crop Effect', 'Тайрах эффект', 'Premiere Pro'),
    ('Motion', 'Хөдөлгөөн', 'Premiere Pro'),
    ('Scale to Frame Size', 'Кадрын хэмжээнд тааруулах', 'Premiere Pro'),
    ('Set to Frame Size', 'Кадрын хэмжээнд тохируулах', 'Premiere Pro'),
    ('Anchor Point', 'Зангилаа цэг', 'Premiere Pro'),
    ('Position', 'Байрлал', 'Premiere Pro'),
    ('Rotation', 'Эргэлт', 'Premiere Pro'),
    ('Anti-flicker Filter', 'Анивчилт арилгах шүүлтүүр', 'Premiere Pro'),
    ('Export Media', 'Медиа экспортлох', 'Premiere Pro'),
    ('Export Settings', 'Экспортын тохиргоо', 'Premiere Pro'),
    ('Send to Media Encoder', 'Media Encoder руу илгээх', 'Premiere Pro'),
    ('Queue', 'Дараалалд нэмэх', 'Premiere Pro'),
    ('Match Source', 'Эхтэй тааруулах', 'Premiere Pro'),
    ('Source Range', 'Эхийн хүрээ', 'Premiere Pro'),
    ('Entire Source', 'Бүх эх', 'Premiere Pro'),
    ('Sequence In/Out', 'Дарааллын эхлэл/төгсгөл', 'Premiere Pro'),
    ('Use Maximum Render Quality', 'Рендерийн дээд чанарыг ашиглах', 'Premiere Pro'),
    ('Use Previews', 'Урьдчилан харахыг ашиглах', 'Premiere Pro'),
    ('Hardware Encoding', 'Техник хангамжийн кодчилол', 'Premiere Pro'),
    ('Software Encoding', 'Програм хангамжийн кодчилол', 'Premiere Pro'),
    ('Estimated File Size: %.1f MB', 'Тооцоолсон файлын хэмжээ: %.1f MB', 'Premiere Pro'),
    ('Estimated File Size: {0}', 'Тооцоолсон файлын хэмжээ: {0}', 'Premiere Pro'),
    ('Rendering %s', '%s рендер хийж байна', 'Premiere Pro'),
    ('Rendering Required', 'Рендер хийх шаардлагатай', 'Premiere Pro'),
    ('Encoding %s', '%s кодлож байна', 'Premiere Pro'),
    ('Encoding passed', 'Кодлолт амжилттай', 'Premiere Pro'),
    ('Encoding failed: %s', 'Кодлолт амжилтгүй: %s', 'Premiere Pro'),
    ('The file "%s" cannot be imported.', '"%s" файлыг импортлох боломжгүй.', 'Premiere Pro'),
    ('This project was saved in a newer version of Premiere Pro.', 'Энэ төслийг Premiere Pro-ийн шинэ хувилбараар хадгалсан байна.', 'Premiere Pro'),
    ('Low disk space. Free up space and try again.', 'Дискний зай бага байна. Зай чөлөөлөөд дахин оролдоно уу.', 'Premiere Pro'),
    ('{count} clips selected', '{count} клип сонгосон', 'Premiere Pro'),
    ('Dropped frames: %d', 'Алдсан кадр: %d', 'Premiere Pro'),
    ('Audio sample rate: %d Hz', 'Дууны түүврийн давтамж: %d Hz', 'Premiere Pro'),
    ('Duration: %s', 'Үргэлжлэх хугацаа: %s', 'Premiere Pro'),
    ('Autosave complete', 'Автомат хадгалалт дууслаа', 'Premiere Pro'),
    ('Recovered project', 'Сэргээсэн төсөл', 'Premiere Pro'),
    ('Razor at Playhead (Ctrl+K)', 'Тоглуулах толгой дээр зүсэх (Ctrl+K)', 'Premiere Pro'),
    ('Add Edit (Cmd+K)', 'Зүсэлт нэмэх (Cmd+K)', 'Premiere Pro'),
    ('Export Media (Ctrl+M)', 'Медиа экспортлох (Ctrl+M)', 'Premiere Pro'),
    ('Export Frame (Ctrl+Shift+E)', 'Кадр экспортлох (Ctrl+Shift+E)', 'Premiere Pro'),
    ('Import (Ctrl+I)', 'Импортлох (Ctrl+I)', 'Premiere Pro'),
    ('New Sequence (Ctrl+N)', 'Шинэ дараалал (Ctrl+N)', 'Premiere Pro'),
    ('Ripple Delete (Shift+Delete)', 'Гулсуулж устгах (Shift+Delete)', 'Premiere Pro'),
    ('Speed/Duration (Ctrl+R)', 'Хурд/Үргэлжлэх хугацаа (Ctrl+R)', 'Premiere Pro'),
    ('Group (Ctrl+G)', 'Бүлэглэх (Ctrl+G)', 'Premiere Pro'),
    ('Link (Ctrl+L)', 'Холбох (Ctrl+L)', 'Premiere Pro'),
    ('Nest (Opt+Cmd+N)', 'Үүрлэх (Opt+Cmd+N)', 'Premiere Pro'),
    ('Add Marker (M)', 'Тэмдэглэгээ нэмэх (M)', 'Premiere Pro'),
    ('Zoom to Sequence (\\)', 'Дарааллыг бүхэлд нь харуулах (\\)', 'Premiere Pro'),
    ('Composition Settings', 'Композицийн тохиргоо', 'After Effects'),
    ('New Composition', 'Шинэ композици', 'After Effects'),
    ('Composition', 'Композици', 'After Effects'),
    ('Pre-compose', 'Урьдчилан композицлох', 'After Effects'),
    ('Project Settings', 'Төслийн тохиргоо', 'After Effects'),
    ('Render Queue', 'Рендерийн дараалал', 'After Effects'),
    ('Add to Render Queue', 'Рендерийн дараалалд нэмэх', 'After Effects'),
    ('Add to Adobe Media Encoder Queue', 'Adobe Media Encoder дараалалд нэмэх', 'After Effects'),
    ('Render Settings', 'Рендерийн тохиргоо', 'After Effects'),
    ('Output Module', 'Гаралтын модуль', 'After Effects'),
    ('Output To', 'Гаралт', 'After Effects'),
    ('Best Settings', 'Хамгийн сайн тохиргоо', 'After Effects'),
    ('Current Settings', 'Одоогийн тохиргоо', 'After Effects'),
    ('Lossless', 'Алдагдгүй', 'After Effects'),
    ('Render', 'Рендер хийх', 'After Effects'),
    ('Stop Render', 'Рендерийг зогсоох', 'After Effects'),
    ('Elapsed: %s', 'Өнгөрсөн хугацаа: %s', 'After Effects'),
    ('Est. Remaining: %s', 'Үлдсэн хугацаа (тооцоо): %s', 'After Effects'),
    ('Rendering frame %d of %d', '%d / %d кадр рендер хийж байна', 'After Effects'),
    ('Keyframe', 'Түлхүүр кадр', 'After Effects'),
    ('Add Keyframe', 'Түлхүүр кадр нэмэх', 'After Effects'),
    ('Easy Ease', 'Зөөлөн шилжилт', 'After Effects'),
    ('Easy Ease In', 'Зөөлөн оролт', 'After Effects'),
    ('Easy Ease Out', 'Зөөлөн гаралт', 'After Effects'),
    ('Keyframe Velocity', 'Түлхүүр кадрын хурд', 'After Effects'),
    ('Keyframe Interpolation', 'Түлхүүр кадрын интерполяци', 'After Effects'),
    ('Toggle Hold Keyframe', 'Барих түлхүүр кадр болгох', 'After Effects'),
    ('Graph Editor', 'График засварлагч', 'After Effects'),
    ('Motion Blur', 'Хөдөлгөөний бүдэгрэл', 'After Effects'),
    ('Enable Motion Blur', 'Хөдөлгөөний бүдэгрэлийг идэвхжүүлэх', 'After Effects'),
    ('Frame Blending', 'Кадр холих', 'After Effects'),
    ('Continuously Rasterize', 'Тасралтгүй растер болгох', 'After Effects'),
    ('Collapse Transformations', 'Хувиргалтыг нэгтгэх', 'After Effects'),
    ('Adjustment Layer', 'Тохируулгын давхарга', 'After Effects'),
    ('Null Object', 'Хоосон объект', 'After Effects'),
    ('Solid', 'Нэг өнгийн давхарга', 'After Effects'),
    ('New Solid', 'Шинэ нэг өнгийн давхарга', 'After Effects'),
    ('Shape Layer', 'Дүрсний давхарга', 'After Effects'),
    ('Camera', 'Камер', 'After Effects'),
    ('New Camera', 'Шинэ камер', 'After Effects'),
    ('Light', 'Гэрэл', 'After Effects'),
    ('New Light', 'Шинэ гэрэл', 'After Effects'),
    ('3D Layer', '3D давхарга', 'After Effects'),
    ('Parent & Link', 'Эцэг ба холбоос', 'After Effects'),
    ('Parent Pick Whip', 'Эцэг сонгох утас', 'After Effects'),
    ('Track Matte', 'Мөрдөх маск', 'After Effects'),
    ('Alpha Matte', 'Альфа маск', 'After Effects'),
    ('Luma Matte', 'Гэрэлтэлтийн маск', 'After Effects'),
    ('Mask Path', 'Маскын зам', 'After Effects'),
    ('Mask Feather', 'Маскын зөөлрөлт', 'After Effects'),
    ('Mask Expansion', 'Маскын тэлэлт', 'After Effects'),
    ('Mask Opacity', 'Маскын тунгалаг бус байдал', 'After Effects'),
    ('Roto Brush Tool', 'Рото бийр', 'After Effects'),
    ('Refine Edge Tool', 'Ирмэг нарийвчлах хэрэгсэл', 'After Effects'),
    ('Puppet Pin Tool', 'Хүүхэлдэйн бэхэлгээний хэрэгсэл', 'After Effects'),
    ('Motion Tracking', 'Хөдөлгөөн мөрдөх', 'After Effects'),
    ('Track Motion', 'Хөдөлгөөн мөрдөх', 'After Effects'),
    ('Stabilize Motion', 'Хөдөлгөөн тогтворжуулах', 'After Effects'),
    ('Camera Tracker', 'Камер мөрдөгч', 'After Effects'),
    ('Content-Aware Fill', 'Агуулгад тохируулан дүүргэх', 'After Effects'),
    ('Expressions', 'Илэрхийллүүд', 'After Effects'),
    ('Add Expression', 'Илэрхийлэл нэмэх', 'After Effects'),
    ('Expression Controls', 'Илэрхийллийн удирдлага', 'After Effects'),
    ('Effects & Presets', 'Эффект ба бэлэн тохиргоо', 'After Effects'),
    ('Animation Presets', 'Анимацийн бэлэн тохиргоо', 'After Effects'),
    ('Save Animation Preset', 'Анимацийн бэлэн тохиргоог хадгалах', 'After Effects'),
    ('Preview', 'Урьдчилан харах', 'After Effects'),
    ('RAM Preview', 'RAM урьдчилан харах', 'After Effects'),
    ('Purge All Memory & Disk Cache', 'Бүх санах ой ба дискний кэшийг цэвэрлэх', 'After Effects'),
    ('Disk Cache', 'Дискний кэш', 'After Effects'),
    ('Work Area Start', 'Ажлын хэсгийн эхлэл', 'After Effects'),
    ('Work Area End', 'Ажлын хэсгийн төгсгөл', 'After Effects'),
    ('Trim Comp to Work Area', 'Композицийг ажлын хэсгээр тайрах', 'After Effects'),
    ('Split Layer', 'Давхаргыг хуваах', 'After Effects'),
    ('Time Stretch', 'Цагийг сунгах', 'After Effects'),
    ('Time-Reverse Layer', 'Давхаргын цагийг урвуулах', 'After Effects'),
    ('Freeze Frame', 'Кадрыг хөлдөөх', 'After Effects'),
    ('Enable Time Remapping', 'Цагийн дахин зураглалыг идэвхжүүлэх', 'After Effects'),
    ('Collect Files', 'Файлуудыг цуглуулах', 'After Effects'),
    ('Reduce Project', 'Төслийг багасгах', 'After Effects'),
    ('Remove Unused Footage', 'Ашиглаагүй бичлэгийг устгах', 'After Effects'),
    ('Consolidate All Footage', 'Бүх бичлэгийг нэгтгэх', 'After Effects'),
    ('Missing footage: %s', 'Бичлэг олдсонгүй: %s', 'After Effects'),
    ('After Effects error: %s', 'After Effects алдаа: %s', 'After Effects'),
    ('An expression error occurred in layer %d.', '%d давхаргад илэрхийллийн алдаа гарлаа.', 'After Effects'),
    ('This project contains %d missing items.', 'Энэ төсөлд %d олдоогүй зүйл байна.', 'After Effects'),
    ('Pre-compose (Ctrl+Shift+C)', 'Урьдчилан композицлох (Ctrl+Shift+C)', 'After Effects'),
    ('New Composition (Ctrl+N)', 'Шинэ композици (Ctrl+N)', 'After Effects'),
    ('Split Layer (Ctrl+Shift+D)', 'Давхаргыг хуваах (Ctrl+Shift+D)', 'After Effects'),
    ('Add to Render Queue (Ctrl+M)', 'Рендерийн дараалалд нэмэх (Ctrl+M)', 'After Effects'),
    ('Duplicate (Ctrl+D)', 'Хувилах (Ctrl+D)', 'After Effects'),
    ('Easy Ease (F9)', 'Зөөлөн шилжилт (F9)', 'After Effects'),
    ('Graph Editor (Shift+F3)', 'График засварлагч (Shift+F3)', 'After Effects'),
    ('New Null Object (Cmd+Opt+Shift+Y)', 'Шинэ хоосон объект (Cmd+Opt+Shift+Y)', 'After Effects'),
    ('Pre-compose (Cmd+Shift+C)', 'Урьдчилан композицлох (Cmd+Shift+C)', 'After Effects'),
    ('Object Mode', 'Объектын горим', 'Blender'),
    ('Edit Mode', 'Засварын горим', 'Blender'),
    ('Pose Mode', 'Байрлалын горим', 'Blender'),
    ('Texture Paint', 'Бүтэц будах', 'Blender'),
    ('Vertex Paint', 'Орой будах', 'Blender'),
    ('Viewport Shading', 'Харагдацын сүүдэрлэлт', 'Blender'),
    ('Wireframe', 'Утасан хүрээ', 'Blender'),
    ('Material Preview', 'Материалын урьдчилсан харагдац', 'Blender'),
    ('Rendered', 'Рендерлэсэн', 'Blender'),
    ('Outliner', 'Бүтцийн жагсаалт', 'Blender'),
    ('Properties', 'Шинж чанар', 'Blender'),
    ('Shader Editor', 'Шейдер засварлагч', 'Blender'),
    ('UV Editor', 'UV засварлагч', 'Blender'),
    ('Dope Sheet', 'Цагийн хүснэгт', 'Blender'),
    ('Nonlinear Animation', 'Шугаман бус анимаци', 'Blender'),
    ('Compositor', 'Композитор', 'Blender'),
    ('Video Sequencer', 'Видео дараалал засварлагч', 'Blender'),
    ('Add Modifier', 'Модификатор нэмэх', 'Blender'),
    ('Mirror Modifier', 'Толин модификатор', 'Blender'),
    ('Array Modifier', 'Массив модификатор', 'Blender'),
    ('Bevel Modifier', 'Налуу ирмэгийн модификатор', 'Blender'),
    ('Boolean Modifier', 'Булийн модификатор', 'Blender'),
    ('Solidify Modifier', 'Зузаатгах модификатор', 'Blender'),
    ('Decimate Modifier', 'Полигон цөөлөх модификатор', 'Blender'),
    ('Armature Modifier', 'Араг ясны модификатор', 'Blender'),
    ('Apply Modifier', 'Модификаторыг хэрэглэх', 'Blender'),
    ('Apply Scale', 'Хэмжээг баталгаажуулах', 'Blender'),
    ('Apply Rotation', 'Эргэлтийг баталгаажуулах', 'Blender'),
    ('Apply All Transforms', 'Бүх хувиргалтыг баталгаажуулах', 'Blender'),
    ('Set Origin', 'Эхлэлийн цэг тохируулах', 'Blender'),
    ('Origin to Geometry', 'Эхлэлийн цэгийг геометрт', 'Blender'),
    ('Shade Smooth', 'Гөлгөр сүүдэрлэх', 'Blender'),
    ('Shade Flat', 'Хавтгай сүүдэрлэх', 'Blender'),
    ('Auto Smooth', 'Автомат гөлгөрлөлт', 'Blender'),
    ('Extrude Region', 'Хэсгийг сунгах', 'Blender'),
    ('Inset Faces', 'Гадаргууг дотогш оруулах', 'Blender'),
    ('Merge by Distance', 'Зайгаар нэгтгэх', 'Blender'),
    ('Recalculate Normals', 'Нормалуудыг дахин тооцоолох', 'Blender'),
    ('Flip Normals', 'Нормалуудыг эргүүлэх', 'Blender'),
    ('Subdivide', 'Хуваах', 'Blender'),
    ('Knife Project', 'Хутгаар тусгах', 'Blender'),
    ('Unwrap', 'Дэлгэх', 'Blender'),
    ('Smart UV Project', 'Ухаалаг UV дэлгэлт', 'Blender'),
    ('Mark Seam', 'Оёдол тэмдэглэх', 'Blender'),
    ('Clear Seam', 'Оёдол арилгах', 'Blender'),
    ('Bake', 'Жигнэх', 'Blender'),
    ('Render Engine', 'Рендер хөдөлгүүр', 'Blender'),
    ('Sampling', 'Түүвэрлэлт', 'Blender'),
    ('Max Samples', 'Дээд түүвэр', 'Blender'),
    ('Render Image (F12)', 'Зураг рендер хийх (F12)', 'Blender'),
    ('Render Animation (Ctrl+F12)', 'Анимаци рендер хийх (Ctrl+F12)', 'Blender'),
    ('View Render (F11)', 'Рендер харах (F11)', 'Blender'),
    ('Join Objects (Ctrl+J)', 'Объектуудыг нэгтгэх (Ctrl+J)', 'Blender'),
    ('Set Parent (Ctrl+P)', 'Эцэг холбох (Ctrl+P)', 'Blender'),
    ('Clear Parent (Alt+P)', 'Эцэг салгах (Alt+P)', 'Blender'),
    ('Duplicate Objects (Shift+D)', 'Объект хувилах (Shift+D)', 'Blender'),
    ('Duplicate Linked (Alt+D)', 'Холбоотой хувилах (Alt+D)', 'Blender'),
    ('Hide Selected (H)', 'Сонгосныг нуух (H)', 'Blender'),
    ('Reveal Hidden (Alt+H)', 'Нуусныг харуулах (Alt+H)', 'Blender'),
    ('Rendering frame {0} | Sample {1}/{2}', '{0} кадр рендер хийж байна | Түүвэр {1}/{2}', 'Blender'),
    ('Verts: %d | Faces: %d | Tris: %d', 'Орой: %d | Гадаргуу: %d | Гурвалжин: %d', 'Blender'),
    ('Remaining: %s', 'Үлдсэн хугацаа: %s', 'Blender'),
    ('Missing external files: {count}', 'Олдоогүй гадаад файл: {count}', 'Blender'),
    ('Auto Layout', 'Автомат байрлал', 'Figma'),
    ('Add Auto Layout', 'Автомат байрлал нэмэх', 'Figma'),
    ('Remove Auto Layout', 'Автомат байрлал арилгах', 'Figma'),
    ('Hug contents', 'Агуулгад багтаах', 'Figma'),
    ('Fill container', 'Савыг дүүргэх', 'Figma'),
    ('Fixed width', 'Тогтмол өргөн', 'Figma'),
    ('Fixed height', 'Тогтмол өндөр', 'Figma'),
    ('Space between', 'Хоорондын зай', 'Figma'),
    ('Horizontal padding', 'Хэвтээ дотоод зай', 'Figma'),
    ('Vertical padding', 'Босоо дотоод зай', 'Figma'),
    ('Corner radius', 'Булангийн радиус', 'Figma'),
    ('Clip content', 'Агуулгыг тайрах', 'Figma'),
    ('Constraints', 'Хязгаарлалт', 'Figma'),
    ('Layout grid', 'Байрлалын тор', 'Figma'),
    ('Component Properties', 'Компонентын шинж чанар', 'Figma'),
    ('Add Variant', 'Хувилбар нэмэх', 'Figma'),
    ('Combine as Variants', 'Хувилбар болгон нэгтгэх', 'Figma'),
    ('Swap Instance', 'Хувилбар солих', 'Figma'),
    ('Reset all changes', 'Бүх өөрчлөлтийг буцаах', 'Figma'),
    ('Go to main component', 'Үндсэн компонент руу очих', 'Figma'),
    ('Publish library', 'Сан нийтлэх', 'Figma'),
    ('Review updates', 'Шинэчлэлтийг хянах', 'Figma'),
    ('Variables', 'Хувьсагчууд', 'Figma'),
    ('Local Styles', 'Дотоод загварууд', 'Figma'),
    ('Color Styles', 'Өнгөний загвар', 'Figma'),
    ('Text Styles', 'Бичвэрийн загвар', 'Figma'),
    ('Effect Styles', 'Эффектийн загвар', 'Figma'),
    ('Dev Mode', 'Хөгжүүлэгчийн горим', 'Figma'),
    ('Inspect', 'Шалгах', 'Figma'),
    ('Copy as CSS', 'CSS хэлбэрээр хуулах', 'Figma'),
    ('Copy as SVG', 'SVG хэлбэрээр хуулах', 'Figma'),
    ('Copy as PNG', 'PNG хэлбэрээр хуулах', 'Figma'),
    ('Flow starting point', 'Урсгалын эхлэх цэг', 'Figma'),
    ('Interaction details', 'Харилцан үйлдлийн дэлгэрэнгүй', 'Figma'),
    ('Smart animate', 'Ухаалаг анимаци', 'Figma'),
    ('On click', 'Дарахад', 'Figma'),
    ('While hovering', 'Хулгана аваачихад', 'Figma'),
    ('Navigate to', 'Шилжих', 'Figma'),
    ('Open overlay', 'Давхар цонх нээх', 'Figma'),
    ('Close overlay', 'Давхар цонх хаах', 'Figma'),
    ('Share prototype', 'Прототип хуваалцах', 'Figma'),
    ('Present', 'Үзүүлэх', 'Figma'),
    ('Resolve comment', 'Сэтгэгдлийг шийдвэрлэх', 'Figma'),
    ('Add Auto Layout (Shift+A)', 'Автомат байрлал нэмэх (Shift+A)', 'Figma'),
    ('Frame Selection (Ctrl+Alt+G)', 'Сонголтыг хүрээлэх (Ctrl+Alt+G)', 'Figma'),
    ('Group Selection (Ctrl+G)', 'Сонголтыг бүлэглэх (Ctrl+G)', 'Figma'),
    ('Ungroup Selection (Ctrl+Shift+G)', 'Бүлгийг задлах (Ctrl+Shift+G)', 'Figma'),
    ('Detach Instance (Ctrl+Alt+B)', 'Хувилбарыг салгах (Ctrl+Alt+B)', 'Figma'),
    ('Export... (Ctrl+Shift+E)', 'Экспортлох... (Ctrl+Shift+E)', 'Figma'),
    ('Show/Hide UI (Ctrl+\\)', 'UI харуулах/нуух (Ctrl+\\)', 'Figma'),
    ('Create Component (Cmd+Opt+K)', 'Компонент үүсгэх (Cmd+Opt+K)', 'Figma'),
    ('Quick Actions (Cmd+K)', 'Хурдан үйлдлүүд (Cmd+K)', 'Figma'),
    ('{count} updates available', '{count} шинэчлэлт бэлэн', 'Figma'),
    ('Export {count} layers', '{count} давхарга экспортлох', 'Figma'),
    ('Published {count} components', '{count} компонент нийтэллээ', 'Figma'),
    ('Specify first point:', 'Эхний цэгийг заана уу:', 'AutoCAD'),
    ('Specify next point or [Undo]:', 'Дараагийн цэгийг заах эсвэл [Буцаах]:', 'AutoCAD'),
    ('Specify base point:', 'Суурь цэгийг заана уу:', 'AutoCAD'),
    ('Specify center point for circle:', 'Тойргийн төв цэгийг заана уу:', 'AutoCAD'),
    ('Specify radius of circle:', 'Тойргийн радиусыг заана уу:', 'AutoCAD'),
    ('Specify rotation angle:', 'Эргүүлэх өнцгийг заана уу:', 'AutoCAD'),
    ('Specify scale factor:', 'Масштабын коэффициентийг заана уу:', 'AutoCAD'),
    ('Specify offset distance:', 'Зэрэгцүүлэх зайг заана уу:', 'AutoCAD'),
    ('Select object to offset:', 'Зэрэгцүүлэх объектыг сонгоно уу:', 'AutoCAD'),
    ('Select cutting edges:', 'Зүсэх ирмэгүүдийг сонгоно уу:', 'AutoCAD'),
    ('Select object to trim:', 'Тайрах объектыг сонгоно уу:', 'AutoCAD'),
    ('Select boundary edges:', 'Хилийн ирмэгүүдийг сонгоно уу:', 'AutoCAD'),
    ('Specify first corner point:', 'Эхний булангийн цэгийг заана уу:', 'AutoCAD'),
    ('Specify other corner point:', 'Нөгөө булангийн цэгийг заана уу:', 'AutoCAD'),
    ('Model Space', 'Загварын орон зай', 'AutoCAD'),
    ('Paper Space', 'Цаасны орон зай', 'AutoCAD'),
    ('Layout', 'Байрлал', 'AutoCAD'),
    ('Viewport', 'Харах цонх', 'AutoCAD'),
    ('Layer Properties', 'Давхаргын шинж чанар', 'AutoCAD'),
    ('Freeze Layer', 'Давхаргыг хөлдөөх', 'AutoCAD'),
    ('Thaw Layer', 'Давхаргыг гэсгээх', 'AutoCAD'),
    ('Isolate Layer', 'Давхаргыг тусгаарлах', 'AutoCAD'),
    ('Unisolate Layer', 'Давхаргын тусгаарлалтыг болих', 'AutoCAD'),
    ('Match Properties', 'Шинж чанар тааруулах', 'AutoCAD'),
    ('Block Editor', 'Блок засварлагч', 'AutoCAD'),
    ('Insert Block', 'Блок оруулах', 'AutoCAD'),
    ('Create Block', 'Блок үүсгэх', 'AutoCAD'),
    ('Explode', 'Задлах', 'AutoCAD'),
    ('External References', 'Гадаад холбоос', 'AutoCAD'),
    ('Attach Xref', 'Xref холбох', 'AutoCAD'),
    ('Dimension Style', 'Хэмжээсийн загвар', 'AutoCAD'),
    ('Linear Dimension', 'Шугаман хэмжээс', 'AutoCAD'),
    ('Aligned Dimension', 'Зэрэгцээ хэмжээс', 'AutoCAD'),
    ('Angular Dimension', 'Өнцгийн хэмжээс', 'AutoCAD'),
    ('Radius Dimension', 'Радиусын хэмжээс', 'AutoCAD'),
    ('Diameter Dimension', 'Диаметрийн хэмжээс', 'AutoCAD'),
    ('Hatch', 'Зурааслалт', 'AutoCAD'),
    ('Polyline', 'Олон шугам', 'AutoCAD'),
    ('Spline', 'Сплайн', 'AutoCAD'),
    ('Fillet', 'Дугуйлах', 'AutoCAD'),
    ('Chamfer', 'Налуулах', 'AutoCAD'),
    ('Polar Tracking', 'Туйлын мөрдөлт', 'AutoCAD'),
    ('Ortho Mode', 'Тэгш өнцгийн горим', 'AutoCAD'),
    ('Dynamic Input', 'Динамик оролт', 'AutoCAD'),
    ('Lineweight', 'Шугамын зузаан', 'AutoCAD'),
    ('Plot', 'Хэвлэх', 'AutoCAD'),
    ('Page Setup Manager', 'Хуудасны тохиргооны менежер', 'AutoCAD'),
    ('Purge', 'Цэвэрлэх', 'AutoCAD'),
    ('Audit', 'Шалгах', 'AutoCAD'),
    ('Recover', 'Сэргээх', 'AutoCAD'),
    ('Drawing Units', 'Зургийн нэгж', 'AutoCAD'),
    ('Toggle Ortho Mode (F8)', 'Тэгш өнцгийн горим асаах/унтраах (F8)', 'AutoCAD'),
    ('Toggle Object Snap (F3)', 'Объектод наалдах асаах/унтраах (F3)', 'AutoCAD'),
    ('Toggle Grid (F7)', 'Тор асаах/унтраах (F7)', 'AutoCAD'),
    ('Toggle Polar Tracking (F10)', 'Туйлын мөрдөлт асаах/унтраах (F10)', 'AutoCAD'),
    ('Area: %.2f m²', 'Талбай: %.2f m²', 'AutoCAD'),
    ('Distance: %.3f mm', 'Зай: %.3f mm', 'AutoCAD'),
    ('Diameter: %.1f mm', 'Диаметр: %.1f mm', 'AutoCAD'),
    ('Drawing file %s is not valid.', '%s зургийн файл буруу байна.', 'AutoCAD'),
    ('{count} objects selected', '{count} объект сонгосон', 'AutoCAD'),
    ('Command: %s', 'Команд: %s', 'AutoCAD'),
    ('Source Control', 'Эх кодын удирдлага', 'VS Code'),
    ('Extensions', 'Өргөтгөлүүд', 'VS Code'),
    ('Run and Debug', 'Ажиллуулах ба дибаг', 'VS Code'),
    ('Explorer', 'Файл хөтөч', 'VS Code'),
    ('Problems', 'Асуудлууд', 'VS Code'),
    ('Output', 'Гаралт', 'VS Code'),
    ('Debug Console', 'Дибаг консол', 'VS Code'),
    ('Stage Changes', 'Өөрчлөлтийг бэлтгэх', 'VS Code'),
    ('Unstage Changes', 'Бэлтгэсэн өөрчлөлтийг буцаах', 'VS Code'),
    ('Stage All Changes', 'Бүх өөрчлөлтийг бэлтгэх', 'VS Code'),
    ('Commit & Push', 'Баталгаажуулаад илгээх', 'VS Code'),
    ('Pull', 'Татах', 'VS Code'),
    ('Push', 'Илгээх', 'VS Code'),
    ('Fetch', 'Шинэчлэл шалгах', 'VS Code'),
    ('Sync Changes', 'Өөрчлөлтийг синк хийх', 'VS Code'),
    ('Create Branch', 'Салбар үүсгэх', 'VS Code'),
    ('Checkout to...', 'Салбар руу шилжих...', 'VS Code'),
    ('Merge Branch', 'Салбар нэгтгэх', 'VS Code'),
    ('Pop Stash', 'Түр хадгалсныг сэргээх', 'VS Code'),
    ('View Git Graph', 'Git график харах', 'VS Code'),
    ('Merge Conflict', 'Нэгтгэлийн зөрчил', 'VS Code'),
    ('Accept Current Change', 'Одоогийн өөрчлөлтийг авах', 'VS Code'),
    ('Accept Incoming Change', 'Ирж буй өөрчлөлтийг авах', 'VS Code'),
    ('Accept Both Changes', 'Хоёр өөрчлөлтийг хоёуланг нь авах', 'VS Code'),
    ('Compare Changes', 'Өөрчлөлтийг харьцуулах', 'VS Code'),
    ('Go to References', 'Лавлагаанууд руу очих', 'VS Code'),
    ('Peek Definition', 'Тодорхойлолтыг шагайх', 'VS Code'),
    ('Find All References', 'Бүх лавлагааг олох', 'VS Code'),
    ('Change All Occurrences', 'Бүх тохиолдлыг өөрчлөх', 'VS Code'),
    ('Toggle Line Comment', 'Мөрийн тайлбар асаах/унтраах', 'VS Code'),
    ('Toggle Block Comment', 'Блок тайлбар асаах/унтраах', 'VS Code'),
    ('Word Wrap', 'Мөр нугалах', 'VS Code'),
    ('Minimap', 'Жижиг зураглал', 'VS Code'),
    ('Breadcrumbs', 'Замын мөр', 'VS Code'),
    ('Split Editor Right', 'Засварлагчийг баруун тийш хуваах', 'VS Code'),
    ('Close Other Editors', 'Бусад засварлагчийг хаах', 'VS Code'),
    ('Close Saved Editors', 'Хадгалсан засварлагчдыг хаах', 'VS Code'),
    ('Reopen Closed Editor', 'Хаасан засварлагчийг дахин нээх', 'VS Code'),
    ('Reveal in File Explorer', 'Файл хөтөч дээр харуулах', 'VS Code'),
    ('Copy Path', 'Замыг хуулах', 'VS Code'),
    ('Copy Relative Path', 'Харьцангуй замыг хуулах', 'VS Code'),
    ('Open Folder...', 'Хавтас нээх...', 'VS Code'),
    ('Open Workspace...', 'Ажлын талбар нээх...', 'VS Code'),
    ('Reload Window', 'Цонхыг дахин ачаалах', 'VS Code'),
    ('Keyboard Shortcuts', 'Гарын товчлолууд', 'VS Code'),
    ('Color Theme', 'Өнгөний загвар', 'VS Code'),
    ('Select Interpreter', 'Хөрвүүлэгч сонгох', 'VS Code'),
    ('Install Extension', 'Өргөтгөл суулгах', 'VS Code'),
    ('Uninstall Extension', 'Өргөтгөл устгах', 'VS Code'),
    ('Disable Extension', 'Өргөтгөл идэвхгүй болгох', 'VS Code'),
    ('Restart Extension Host', 'Өргөтгөлийн орчныг дахин эхлүүлэх', 'VS Code'),
    ('Find in Files (Ctrl+Shift+F)', 'Файлуудаас хайх (Ctrl+Shift+F)', 'VS Code'),
    ('Replace in Files (Ctrl+Shift+H)', 'Файлуудад солих (Ctrl+Shift+H)', 'VS Code'),
    ('Toggle Sidebar (Ctrl+B)', 'Хажуугийн самбар нээх/хаах (Ctrl+B)', 'VS Code'),
    ('Go to Line/Column... (Ctrl+G)', 'Мөр/багана руу очих... (Ctrl+G)', 'VS Code'),
    ('Toggle Line Comment (Ctrl+/)', 'Мөрийн тайлбар асаах/унтраах (Ctrl+/)', 'VS Code'),
    ('Delete Line (Ctrl+Shift+K)', 'Мөр устгах (Ctrl+Shift+K)', 'VS Code'),
    ('Command Palette (Cmd+Shift+P)', 'Командын самбар (Cmd+Shift+P)', 'VS Code'),
    ('Go to Symbol in Workspace... (Ctrl+T)', 'Ажлын талбар дахь тэмдэг рүү очих... (Ctrl+T)', 'VS Code'),
    ('Quick Fix... (Ctrl+.)', 'Хурдан засвар... (Ctrl+.)', 'VS Code'),
    ('Open Settings (Ctrl+,)', 'Тохиргоо нээх (Ctrl+,)', 'VS Code'),
    ("Unable to write file '%s'", "'%s' файлыг бичиж чадсангүй", 'VS Code'),
    ("File '%s' has been deleted on disk.", "'%s' файл диск дээрээс устсан байна.", 'VS Code'),
    ('{count} results in {files} files', '{files} файлд {count} илэрц', 'VS Code'),
    ('{count} staged changes', '{count} бэлтгэсэн өөрчлөлт', 'VS Code'),
    ('Ln {0}, Col {1}', 'Мөр {0}, Багана {1}', 'VS Code'),
    ('Spaces: %d', 'Зай: %d', 'VS Code'),
    ('UTF-8', 'UTF-8 кодчилол', 'VS Code'),
    ('Freeze Panes', 'Хэсэг хөлдөөх', 'Excel'),
    ('Freeze Top Row', 'Дээд мөрийг хөлдөөх', 'Excel'),
    ('Freeze First Column', 'Эхний баганыг хөлдөөх', 'Excel'),
    ('Unfreeze Panes', 'Хөлдөлтийг арилгах', 'Excel'),
    ('Conditional Formatting', 'Нөхцөлт форматлалт', 'Excel'),
    ('Data Validation', 'Өгөгдөл шалгах', 'Excel'),
    ('Remove Duplicates', 'Давхардлыг арилгах', 'Excel'),
    ('Flash Fill', 'Хурдан дүүргэлт', 'Excel'),
    ('AutoSum', 'Автомат нийлбэр', 'Excel'),
    ('Sort A to Z', 'А-Я дарааллаар эрэмбэлэх', 'Excel'),
    ('Sort Z to A', 'Я-А дарааллаар эрэмбэлэх', 'Excel'),
    ('Custom Sort', 'Тусгай эрэмбэлэлт', 'Excel'),
    ('Filter', 'Шүүлтүүр', 'Excel'),
    ('Clear Filter', 'Шүүлтүүр арилгах', 'Excel'),
    ('Format Cells', 'Нүдийг форматлах', 'Excel'),
    ('Number Format', 'Тооны формат', 'Excel'),
    ('Wrap Text', 'Текстийг мөр нугалах', 'Excel'),
    ('Shrink to Fit', 'Багтааж жижигрүүлэх', 'Excel'),
    ('Insert Sheet', 'Хуудас нэмэх', 'Excel'),
    ('Rename Sheet', 'Хуудасны нэр солих', 'Excel'),
    ('Delete Sheet', 'Хуудас устгах', 'Excel'),
    ('Move or Copy Sheet', 'Хуудсыг зөөх эсвэл хуулах', 'Excel'),
    ('Protect Sheet', 'Хуудсыг хамгаалах', 'Excel'),
    ('Protect Workbook', 'Ажлын номыг хамгаалах', 'Excel'),
    ('Trace Precedents', 'Эх нүднүүдийг мөрдөх', 'Excel'),
    ('Trace Dependents', 'Хамааралтай нүднүүдийг мөрдөх', 'Excel'),
    ('Evaluate Formula', 'Томьёог шалгах', 'Excel'),
    ('Show Formulas', 'Томьёонуудыг харуулах', 'Excel'),
    ('Insert Chart', 'Диаграм оруулах', 'Excel'),
    ('Recommended Charts', 'Санал болгох диаграмууд', 'Excel'),
    ('Insert Slicer', 'Шүүгч оруулах', 'Excel'),
    ('Refresh All', 'Бүгдийг шинэчлэх', 'Excel'),
    ('Get Data', 'Өгөгдөл татах', 'Excel'),
    ('Power Query Editor', 'Power Query засварлагч', 'Excel'),
    ('Goal Seek', 'Зорилтот утга хайх', 'Excel'),
    ('What-If Analysis', 'Таамаглалын шинжилгээ', 'Excel'),
    ('Subtotal', 'Дэд нийлбэр', 'Excel'),
    ('Group Rows', 'Мөрүүдийг бүлэглэх', 'Excel'),
    ('Ungroup Rows', 'Мөрүүдийн бүлгийг задлах', 'Excel'),
    ('Paste Values', 'Зөвхөн утгыг буулгах', 'Excel'),
    ('Paste Formulas', 'Томьёог буулгах', 'Excel'),
    ('Transpose', 'Мөр баганыг солих', 'Excel'),
    ('Format Cells (Ctrl+1)', 'Нүдийг форматлах (Ctrl+1)', 'Excel'),
    ('AutoSum (Alt+=)', 'Автомат нийлбэр (Alt+=)', 'Excel'),
    ('Toggle Filter (Ctrl+Shift+L)', 'Шүүлтүүр асаах/унтраах (Ctrl+Shift+L)', 'Excel'),
    ('Insert Table (Ctrl+T)', 'Хүснэгт оруулах (Ctrl+T)', 'Excel'),
    ('Edit Cell (F2)', 'Нүд засах (F2)', 'Excel'),
    ('Circular reference warning', 'Тойрог лавлагааны анхааруулга', 'Excel'),
    ('We found a problem with this formula.', 'Энэ томьёонд алдаа олдлоо.', 'Excel'),
    ('#DIV/0!', '#DIV/0!', 'Excel'),
    ('#VALUE!', '#VALUE!', 'Excel'),
    ('#REF!', '#REF!', 'Excel'),
    ('#NAME?', '#NAME?', 'Excel'),
    ('#NUM!', '#NUM!', 'Excel'),
    ('#SPILL!', '#SPILL!', 'Excel'),
    ('{count} of {total} records found', '{total} бичлэгээс {count} олдлоо', 'Excel'),
    ('Sum: %.2f | Average: %.2f', 'Нийлбэр: %.2f | Дундаж: %.2f', 'Excel'),
    ('Count: %d', 'Тоо: %d', 'Excel'),
    ('Command not found: %s', 'Команд олдсонгүй: %s', 'Terminal'),
    ('Permission denied: %s', 'Хандах эрхгүй: %s', 'Terminal'),
    ('No such file or directory: %s', 'Ийм файл эсвэл хавтас олдсонгүй: %s', 'Terminal'),
    ('Process exited with code %d', 'Процесс %d кодоор дууслаа', 'Terminal'),
    ('Connection timed out', 'Холболтын хугацаа дууслаа', 'Terminal'),
    ('Connection refused', 'Холболт татгалзагдлаа', 'Terminal'),
    ('Operation not permitted', 'Үйлдлийг зөвшөөрөхгүй', 'Terminal'),
    ('Read-only file system', 'Зөвхөн унших файлын систем', 'Terminal'),
    ('No space left on device', 'Төхөөрөмж дээр сул зай үлдсэнгүй', 'Terminal'),
    ('Address already in use', 'Хаяг аль хэдийн ашиглагдаж байна', 'Terminal'),
    ('Authentication failed', 'Нэвтрэлт баталгаажсангүй', 'Terminal'),
    ('Host key verification failed', 'Хостын түлхүүр баталгаажуулалт амжилтгүй', 'Terminal'),
    ('Working tree clean', 'Ажлын мод цэвэр байна', 'Terminal'),
    ('Changes not staged for commit', 'Баталгаажуулахад бэлтгэгдээгүй өөрчлөлтүүд', 'Terminal'),
    ('Untracked files', 'Хянагдаагүй файлууд', 'Terminal'),
    ("Your branch is up to date with '%s'.", "Таны салбар '%s'-тэй шинэчлэгдсэн байна.", 'Terminal'),
    ('Merge conflict in %s', '%s файлд нэгтгэлийн зөрчил гарлаа', 'Terminal'),
    ('Detached HEAD state', 'Салсан HEAD төлөв', 'Terminal'),
    ('Clear Terminal (Ctrl+L)', 'Терминал цэвэрлэх (Ctrl+L)', 'Terminal'),
    ('Interrupt Process (Ctrl+C)', 'Процессыг таслах (Ctrl+C)', 'Terminal'),
    ('Search Command History (Ctrl+R)', 'Командын түүхээс хайх (Ctrl+R)', 'Terminal'),
    ('New Shell Tab (Cmd+T)', 'Шинэ терминал таб (Cmd+T)', 'Terminal'),
    ('Split Pane Vertically (Cmd+D)', 'Самбарыг босоогоор хуваах (Cmd+D)', 'Terminal'),
    ('Split Pane Horizontally (Cmd+Shift+D)', 'Самбарыг хэвтээгээр хуваах (Cmd+Shift+D)', 'Terminal'),
    ('Downloading package %s (%d/%d)', '%s багцыг татаж байна (%d/%d)', 'Terminal'),
    ('Installing {count} packages...', '{count} багц суулгаж байна...', 'Terminal'),
    ('Build succeeded in %.2f s', 'Бүтээлт %.2f сек-т амжилттай дууслаа', 'Terminal'),
    ('Build failed with {count} errors', 'Бүтээлт {count} алдаатай зогслоо', 'Terminal'),
    ('Listening on port %d', '%d порт дээр сонсож байна', 'Terminal'),
    ('System Settings', 'Системийн тохиргоо', 'OS'),
    ('System Preferences', 'Системийн тохиргоо', 'OS'),
    ('Display Settings', 'Дэлгэцийн тохиргоо', 'OS'),
    ('Sound Settings', 'Дууны тохиргоо', 'OS'),
    ('Network & Internet', 'Сүлжээ ба интернэт', 'OS'),
    ('Privacy & Security', 'Нууцлал ба аюулгүй байдал', 'OS'),
    ('Accessibility', 'Хүртээмж', 'OS'),
    ('Notifications', 'Мэдэгдлүүд', 'OS'),
    ('Storage', 'Хадгалах сан', 'OS'),
    ('Task Manager', 'Даалгаврын менежер', 'OS'),
    ('Activity Monitor', 'Үйл ажиллагааны хянагч', 'OS'),
    ('Force Quit', 'Хүчээр хаах', 'OS'),
    ('End Task', 'Даалгаврыг дуусгах', 'OS'),
    ('Not Responding', 'Хариу өгөхгүй байна', 'OS'),
    ('Restart Now', 'Одоо дахин ачаалах', 'OS'),
    ('Remind Me Later', 'Дараа сануулах', 'OS'),
    ("Don't Save", 'Хадгалахгүй', 'OS'),
    ('Save Changes', 'Өөрчлөлтийг хадгалах', 'OS'),
    ('Discard', 'Хаях', 'OS'),
    ('Continue', 'Үргэлжлүүлэх', 'OS'),
    ('Skip', 'Алгасах', 'OS'),
    ('Retry', 'Дахин оролдох', 'OS'),
    ('Details', 'Дэлгэрэнгүй', 'OS'),
    ('Show in Folder', 'Хавтас дотор харуулах', 'OS'),
    ('Reveal in Finder', 'Finder дээр харуулах', 'OS'),
    ('Move to Trash', 'Хогийн сав руу зөөх', 'OS'),
    ('Empty Trash', 'Хогийн савыг хоослох', 'OS'),
    ('Compress', 'Шахах', 'OS'),
    ('Extract All...', 'Бүгдийг задлах...', 'OS'),
    ('Get Info', 'Мэдээлэл авах', 'OS'),
    ('Open With', 'Програмаар нээх', 'OS'),
    ('Run as Administrator', 'Администраторын эрхээр ажиллуулах', 'OS'),
    ('Share via AirDrop', 'AirDrop-оор хуваалцах', 'OS'),
    ('Allow "{app}" to record this computer\'s screen?', '"{app}"-д энэ компьютерийн дэлгэцийг бичихийг зөвшөөрөх үү?', 'OS'),
    ('Allow "{app}" to access the microphone?', '"{app}"-д микрофонд хандахыг зөвшөөрөх үү?', 'OS'),
    ('Allow "{app}" to control this computer using accessibility features?', '"{app}"-д хүртээмжийн функцээр энэ компьютерийг удирдахыг зөвшөөрөх үү?', 'OS'),
    ('Allow "{app}" to access files in your Documents folder?', '"{app}"-д Баримтууд хавтас дахь файлуудад хандахыг зөвшөөрөх үү?', 'OS'),
    ('Allow "{app}" to access files on your Desktop?', '"{app}"-д Ширээний дэлгэц дээрх файлуудад хандахыг зөвшөөрөх үү?', 'OS'),
    ('Do you want to allow this app to make changes to your device?', 'Энэ програм таны төхөөрөмжид өөрчлөлт оруулахыг зөвшөөрөх үү?', 'OS'),
    ('Are you sure you want to permanently delete %s?', '%s-г бүрмөсөн устгахдаа итгэлтэй байна уу?', 'OS'),
    ('Are you sure you want to move {count} items to the Trash?', '{count} зүйлийг Хогийн сав руу зөөхдөө итгэлтэй байна уу?', 'OS'),
    ('The file %s is read-only.', '%s файл нь зөвхөн унших горимтой.', 'OS'),
    ('The destination already has a file named "%s".', 'Очих хавтаст "%s" нэртэй файл аль хэдийн байна.', 'OS'),
    ('Replace the file in the destination', 'Очих хавтас дахь файлыг солих', 'OS'),
    ('Skip this file', 'Энэ файлыг алгасах', 'OS'),
    ('Keep both files', 'Хоёр файлыг хоёуланг нь хадгалах', 'OS'),
    ('Copying {count} items to %s...', '{count} зүйлийг %s руу хуулж байна...', 'OS'),
    ('Moving {count} items...', '{count} зүйлийг зөөж байна...', 'OS'),
    ('Deleting {count} items...', '{count} зүйлийг устгаж байна...', 'OS'),
    ('About %d seconds remaining', 'Ойролцоогоор %d секунд үлдлээ', 'OS'),
    ('About %d minutes remaining', 'Ойролцоогоор %d минут үлдлээ', 'OS'),
    ('Transfer speed: %.1f MB/s', 'Дамжуулах хурд: %.1f MB/s', 'OS'),
    ('No internet connection', 'Интернэт холболтгүй байна', 'OS'),
    ('Connected to %s', '%s-тэй холбогдсон', 'OS'),
    ('Unable to connect to %s', '%s-тэй холбогдож чадсангүй', 'OS'),
    ('Incorrect password. Please try again.', 'Нууц үг буруу байна. Дахин оролдоно уу.', 'OS'),
    ('Your battery is running low (%d%%).', 'Таны батарей дуусаж байна (%d%%).', 'OS'),
    ('Plugged in, charging (%d%%)', 'Цэнэглэгчид залгасан, цэнэглэж байна (%d%%)', 'OS'),
    ('Software Update Available', 'Програмын шинэчлэлт бэлэн боллоо', 'OS'),
    ('Installing update %.1f%%', 'Шинэчлэлт суулгаж байна %.1f%%', 'OS'),
    ('Spotlight Search (Cmd+Space)', 'Spotlight хайлт (Cmd+Space)', 'OS'),
    ('Force Quit Applications (Cmd+Opt+Esc)', 'Програмыг хүчээр хаах (Cmd+Opt+Esc)', 'OS'),
    ('Lock Screen (Win+L)', 'Дэлгэц түгжих (Win+L)', 'OS'),
    ('Task Manager (Ctrl+Shift+Esc)', 'Даалгаврын менежер (Ctrl+Shift+Esc)', 'OS'),
    ('Switch Window (Cmd+Tab)', 'Цонх солих (Cmd+Tab)', 'OS'),
    ('Take Screenshot (Cmd+Shift+4)', 'Дэлгэцийн зураг авах (Cmd+Shift+4)', 'OS'),
    ('Snipping Tool (Win+Shift+S)', 'Дэлгэц тайрах хэрэгсэл (Win+Shift+S)', 'OS'),
    ('Cannot open %s because the developer cannot be verified.', 'Хөгжүүлэгчийг баталгаажуулах боломжгүй тул %s-г нээж чадахгүй.', 'OS'),
    ('Disk %s was not ejected properly.', '%s дискийг зөв салгаагүй байна.', 'OS'),
    ('Export to .svg', '.svg руу экспортлох', 'Illustrator'),
    ('Export to .ai', '.ai руу экспортлох', 'Illustrator'),
    ('Save as .aep', '.aep болгон хадгалах', 'After Effects'),
    ('Save as .prproj', '.prproj болгон хадгалах', 'Premiere Pro'),
    ('Import .srt subtitles', '.srt хадмал импортлох', 'Premiere Pro'),
    ('Export .fig file', '.fig файл экспортлох', 'Figma'),
    ('Import .fbx model', '.fbx загвар импортлох', 'Blender'),
    ('Export .glb file', '.glb файл экспортлох', 'Blender'),
    ('Open .json file', '.json файл нээх', 'VS Code'),
]

# RainyDive v2 additions: harder noisy Mongolian voice commands.
# Each item: (utterance, action object, category). Objects are built with A()/S() from the main script.

def dive_v2_items(A, S):
    items = []

    def add(utt, obj, cat="hard"):
        items.append((utt, obj, cat))

    # ---- ASR typos / homophones / spoken fillers on app commands ----
    app_open = {
        "Chrome": ["хроммоо нээ", "хроом нээчих", "ээ хром нээгээч", "за хром нээ дээ", "хром нээ нээ", "google chrom нээ", "гугэл хром нээ", "хром асаагаач дээ"],
        "Photoshop": ["потошоп нээ", "фотошоп нэээ", "ээ фотошоп асаа", "за фотошопоо нээчих", "photo shop нээ", "фотошоб нээж өг"],
        "VS Code": ["виэс код нээ", "вээс код нээчих", "ээ ви эс код асаа", "vs cod нээ", "ви эс кодоо нээж өг дээ"],
        "Excel": ["эксэл нээ", "экселл нээчих", "ээ эксел асаа", "за экселээ нээ дээ", "exel нээ"],
        "Word": ["вордд нээ", "ээ ворд нээ", "за вордоо нээчих", "мс ворд нээ"],
        "Blender": ["блендэр нээ", "ээ блендер асаа", "за блендерээ нээчих", "blendr нээ"],
        "AutoCAD": ["автокадд нээ", "ээ автокад асаа", "за автокадаа нээчих", "auto cad нээ"],
        "Figma": ["фигмаа нээ", "ээ фигма асаа", "за фигма нээчих", "figmaa нээ"],
        "Premiere Pro": ["премиер про нээ", "ээ премьер асаа", "за премьер про нээчих", "premier pro нээ"],
        "Telegram": ["телеграмм нээ", "ээ телеграм нээ", "за телеграмаа нээчих", "telegam нээ"],
        "Spotify": ["спотифайй нээ", "ээ спотифай асаа", "за спотифай нээчих", "spotifay нээ"],
        "Terminal": ["терминалл нээ", "ээ терминал нээ", "за терминалаа нээчих", "терминал асаагаач"],
        "Settings": ["тохиргоогоо нээ", "ээ тохиргоо нээ", "за сеттинг нээчих", "тохиргоо руугаа ор"],
        "YouTube": ["юүтүүб нээ", "ээ юүтүб нээ", "за ютуб нээчих", "юү түб асаа"],
        "Calculator": ["тооны машинаа нээ", "ээ калькулятор нээ", "за тооны машин нээчих"],
        "Notepad": ["ноутпаад нээ", "ээ тэмдэглэлийн дэвтэр нээ", "за notepad нээчих"],
        "File Explorer": ["файл эксплорэр нээ", "ээ файлын хөтөч нээ", "за explorer нээчих"],
        "Finder": ["файндэр нээ", "ээ finder нээ", "за файндер нээчих"],
    }
    for app, utts in app_open.items():
        for u in utts:
            add(u, A("open_app", app=app), "app_noisy")

    app_close = {
        "Chrome": ["хроммоо хаа", "ээ хром хаа", "за хромоо хаачих", "хром унтраагаач дээ"],
        "Photoshop": ["потошоп хаа", "ээ фотошоп хаа", "за фотошопоо хаагаач"],
        "VS Code": ["виэс код хаа", "ээ ви эс код хаа", "за вс кодоо хаачих"],
        "Excel": ["эксэл хаа", "ээ эксел хаа", "за экселээ хаачих"],
        "Word": ["ээ ворд хаа", "за вордоо хаачих", "ворд унтраагаач"],
        "Blender": ["ээ блендер хаа", "за блендерээ хаачих", "блендэр хаа"],
        "Telegram": ["ээ телеграм хаа", "за телеграмаа хаачих"],
        "Spotify": ["ээ спотифай хаа", "за спотифайгаа хаачих"],
        "Figma": ["ээ фигма хаа", "за фигмаа хаачих"],
        "AutoCAD": ["ээ автокад хаа", "за автокадаа хаачих"],
    }
    for app, utts in app_close.items():
        for u in utts:
            add(u, A("close_app", app=app), "app_noisy")

    app_switch = {
        "Chrome": ["ээ хром руу шилж", "за хром дээр оч", "хром руугаа оччих"],
        "Photoshop": ["ээ фотошоп руу шилж", "за фотошоп дээр оч", "потошоп руу оч"],
        "VS Code": ["ээ ви эс код руу шилж", "за вс код дээр оч", "виэс код руу буц"],
        "Excel": ["ээ эксел руу шилж", "за эксел дээр оч", "эксэл рүү буц"],
        "Blender": ["ээ блендер рүү шилж", "за блендер дээр оч"],
        "Telegram": ["ээ телеграм руу шилж", "за телеграм дээр оч"],
        "Figma": ["ээ фигма руу шилж", "за фигма дээр оч"],
        "Word": ["ээ ворд руу шилж", "за ворд дээр оч"],
    }
    for app, utts in app_switch.items():
        for u in utts:
            add(u, A("switch_app", app=app), "app_noisy")

    # ---- window / tab noisy ----
    window = {
        "minimize_window": ["ээ цонхоо багасга", "за цонхоо багасгачих", "цонхоо багасга багасга", "цонхоо доош нь буулгаач дээ", "цонхо багасага"],
        "maximize_window": ["ээ цонхоо томосго", "за цонхоо томосгочих", "цонхоо дэлгэц дүүргээч дээ", "цонхо томосго"],
        "restore_window": ["ээ цонхоо хэвийн болго", "за цонхоо өмнөх хэмжээнд нь оруул", "цонхоо буцааж хэвийн хэмжээнд оруулаач"],
        "close_window": ["ээ цонхоо хаа", "за цонхоо хаачих", "цонхоо хаа хаа", "энэ цонхоо хаагаач дээ"],
        "close_tab": ["ээ табаа хаа", "за табаа хаачих", "табаа хаа хаа", "энэ табыг хаагаач дээ"],
        "reopen_tab": ["ээ хаасан табаа буцааж нээ", "за сүүлд хаасан табыг нээ", "хаагдсан табаа эргүүлж нээчих"],
        "new_tab": ["ээ шинэ таб нээ", "за шинэ таб нээчих", "шинэ таб нээ нээ", "дахин нэг шинэ таб нээгээч"],
        "next_tab": ["ээ дараагийн таб руу шилж", "за дараагийн таб", "дараагийн таб руу очооч дээ"],
        "previous_tab": ["ээ өмнөх таб руу шилж", "за өмнөх таб", "өмнөх таб руу буцаач дээ"],
        "switch_window": ["ээ цонх соль", "за дараагийн цонх руу шилж", "өөр цонх руу шилжээч дээ"],
    }
    for action, utts in window.items():
        for u in utts:
            add(u, A(action), "window_noisy")
    for u in ["ээ цонхоо зүүн тийш наа", "за цонхоо зүүн талд байрлуул", "цонхоо зүүн тийш нь наагаач дээ"]:
        add(u, A("snap_window", side="left"), "window_noisy")
    for u in ["ээ цонхоо баруун тийш наа", "за цонхоо баруун талд байрлуул", "цонхоо баруун тийш нь наагаач дээ", "цонхоо баруун тал руу наа"]:
        add(u, A("snap_window", side="right"), "window_noisy")

    # ---- system / media noisy ----
    system = {
        "volume_up": ["ээ дууг нэм", "за дуугаа чангал", "дуугаа жаахан чангалаач дээ", "дууг нэм нэм", "дуугаа өсгөөч"],
        "volume_down": ["ээ дууг багасга", "за дуугаа намсга", "дууг жаахан багасгаач дээ", "дууг багасга багасга"],
        "mute": ["ээ дууг хаа", "за дуугаа хаачих", "дууг унтраагаач дээ", "дууг бүрэн хаа"],
        "unmute": ["ээ дууг нээ", "за дуугаа буцааж нээ", "дууг буцааж асаагаач"],
        "brightness_up": ["ээ гэрлийг нэм", "за дэлгэцийн гэрлийг нэм", "дэлгэцийн гэрлийг нэмээч дээ"],
        "brightness_down": ["ээ гэрлийг багасга", "за дэлгэцийн гэрлийг бууруул", "дэлгэцийн гэрлийг багасгаач дээ"],
        "screenshot": ["ээ скриншот ав", "за дэлгэцийн зураг ав", "дэлгэцийн зураг аваач дээ", "скрин авчих"],
        "lock_screen": ["ээ дэлгэцээ түгж", "за компьютероо түгж", "дэлгэцээ түгжээч дээ", "компьютер түгжчих"],
        "sleep": ["ээ компьютероо унтуул", "за нойрны горимд оруул", "компьютероо унтуулаач дээ"],
        "shutdown": ["ээ компьютероо унтраа", "за компьютероо унтраачих", "компьютероо унтраагаач дээ"],
        "restart": ["ээ компьютероо дахин ачаал", "за дахин ачаал", "компьютероо дахин ачаалаач дээ"],
        "wifi_on": ["ээ вайфай асаа", "за wifi асаа", "вайфайгаа асаагаач дээ"],
        "wifi_off": ["ээ вайфай унтраа", "за wifi унтраа", "вайфайгаа унтраагаач дээ"],
        "bluetooth_on": ["ээ блютүүт асаа", "за bluetooth асаа", "блютүүтээ асаагаач"],
        "bluetooth_off": ["ээ блютүүт унтраа", "за bluetooth унтраа", "блютүүтээ унтраагаач"],
        "play_media": ["ээ тоглуул", "за дуугаа тоглуул", "хөгжмөө тоглуулаач дээ"],
        "pause_media": ["ээ түр зогсоо", "за дуугаа зогсоо", "түр зогсоогооч дээ"],
        "next_track": ["ээ дараагийн дуу", "за дараагийн дуу руу шилж", "дараагийн дууг тоглуулаач дээ"],
        "previous_track": ["ээ өмнөх дуу", "за өмнөх дуу руу буц", "өмнөх дууг тоглуулаач дээ"],
    }
    for action, utts in system.items():
        for u in utts:
            add(u, A(action), "system_noisy")
    for n, utts in {
        15: ["дууг арван тав болго", "ээ дууг 15 болго"],
        35: ["дууг гучин тав болго", "за дууг 35 хувь болго"],
        45: ["дууг дөчин тав болго", "дууг 45 дээр тавиач"],
        55: ["дууг тавин тав болго", "ээ дууг 55 болго"],
        65: ["дууг жаран тав болго", "за дууг 65 хувь болго"],
        85: ["дууг наян тав болго", "дууг 85 дээр тавиач"],
    }.items():
        for u in utts:
            add(u, A("set_volume", level=n), "system_noisy")

    # ---- edit / file / browser noisy ----
    edit = {
        "copy": ["ээ хуул", "за хуулчих", "үүнийг хуулаач дээ"],
        "paste": ["ээ буулга", "за буулгачих", "энд буулгаач дээ"],
        "cut": ["ээ хайчил", "за хайчилчих", "үүнийг хайчлаач дээ"],
        "undo": ["ээ буцаа", "за буцаачих", "сүүлийн үйлдлээ буцаагаач дээ", "буцаа буцаа"],
        "redo": ["ээ дахин хий", "за дахин хийчих", "буцааснаа дахин хийгээч"],
        "save": ["ээ хадгал", "за хадгалчих", "файлаа хадгалаач дээ", "хадгал хадгал"],
        "select_all": ["ээ бүгдийг сонго", "за бүгдийг нь сонго", "бүгдийг сонгооч дээ"],
        "zoom_in": ["ээ томруул", "за ойртуул", "жаахан томруулаач дээ"],
        "zoom_out": ["ээ жижигрүүл", "за холдуул", "жаахан жижигрүүлээч дээ"],
        "new_file": ["ээ шинэ файл үүсгэ", "за шинэ файл нээ", "шинэ файл үүсгээч дээ"],
        "print": ["ээ хэвлэ", "за хэвлэчих", "үүнийг хэвлээч дээ"],
        "refresh": ["ээ шинэчил", "за хуудсаа шинэчил", "хуудсаа дахин ачаалаач дээ"],
        "go_back": ["ээ буц", "за буцаж оч", "өмнөх хуудас руу буцаач дээ"],
        "go_forward": ["ээ урагшаа", "за урагш оч", "дараагийн хуудас руу очооч дээ"],
        "new_layer": ["ээ шинэ давхарга үүсгэ", "за шинэ давхарга нэм", "фотошоп дээр шинэ давхарга нэмээч дээ"],
        "insert_row": ["ээ мөр нэм", "за шинэ мөр оруул", "эксел дээр мөр нэмээч дээ"],
        "insert_column": ["ээ багана нэм", "за шинэ багана оруул", "эксел дээр багана нэмээч дээ"],
        "format_code": ["ээ кодоо форматла", "за кодоо цэгцэл", "кодоо форматлаач дээ"],
        "scroll": None,
    }
    for action, utts in edit.items():
        if not utts:
            continue
        for u in utts:
            add(u, A(action), "edit_noisy")
    for u in ["ээ доош гүйлгэ", "за доошоо гүйлгэ", "хуудсаа доош гүйлгээч дээ"]:
        add(u, A("scroll", direction="down"), "edit_noisy")
    for u in ["ээ дээш гүйлгэ", "за дээшээ гүйлгэ", "хуудсаа дээш гүйлгээч дээ"]:
        add(u, A("scroll", direction="up"), "edit_noisy")
    for u, fn in [
        ("ээ өөр нэрээр хадгал", None), ("за өөрөөр хадгалчих", None),
        ("тайлан гэж өөр нэрээр хадгал", "тайлан"), ("төсөл гэж хадгалаач", "төсөл"),
    ]:
        add(u, A("save_as", filename=fn) if fn else A("save_as"), "edit_noisy")
    for u, q in [
        ("ээ хай", None), ("за хайлт нээ", None),
        ("алдаа гэж хай", "алдаа"), ("нийлбэр гэж хайгаач", "нийлбэр"),
    ]:
        add(u, A("find", query=q) if q else A("find"), "edit_noisy")

    # ---- web search / type / click / url with noise ----
    for q, utts in {
        "монголын цаг агаар": ["ээ монголын цаг агаар хай", "за монголын цаг агаар хайгаач"],
        "долларын ханш": ["ээ долларын ханш хай", "долларын ханш хайгаач дээ"],
        "python хичээл": ["ээ python хичээл хай", "за пайтон хичээл хай"],
        "улаанбаатарын мэдээ": ["ээ улаанбаатарын мэдээ хай", "улаанбаатарын мэдээ хайгаач дээ"],
    }.items():
        for u in utts:
            add(u, A("web_search", query=q), "web_noisy")
    for t, utts in {
        "сайн байна уу": ["ээ сайн байна уу гэж бич", "за сайн байна уу гэж биччих"],
        "баярлалаа": ["ээ баярлалаа гэж бич", "баярлалаа гэж бичээч дээ"],
        "git status": ["ээ git status гэж бич", "за git status гэж шив"],
    }.items():
        for u in utts:
            add(u, A("type_text", text=t), "web_noisy")
    for spoken, target, utts in [
        ("хадгалах", "хадгалах", ["ээ хадгалах товч дээр дар", "за хадгалах дээр дарчих"]),
        ("нэвтрэх", "нэвтрэх", ["ээ нэвтрэх товч дээр дар", "нэвтрэх дээр дараач дээ"]),
        ("цуцлах", "цуцлах", ["ээ цуцлах товч дээр дар", "за цуцлах дээр дар"]),
        ("илгээх", "илгээх", ["ээ илгээх товч дээр дар", "илгээх дээр дараач дээ"]),
    ]:
        for u in utts:
            add(u, A("click", target=target), "web_noisy")
    for url, utts in {
        "youtube.com": ["ээ youtube.com руу ор", "за юүтүб рүү ор"],
        "gmail.com": ["ээ gmail.com руу ор", "gmail руу орооч дээ"],
        "github.com": ["ээ github.com руу ор", "за гитхаб руу ор"],
        "news.mn": ["ээ news.mn руу ор", "news.mn сайт руу орооч"],
    }.items():
        for u in utts:
            add(u, A("open_url", url=url), "web_noisy")

    # ---- multi-step chains ----
    chains = [
        ("ээ хром нээгээд шинэ таб нээ", S(A("open_app", app="Chrome"), A("new_tab"))),
        ("за фотошоп нээгээд шинэ давхарга үүсгэ", S(A("open_app", app="Photoshop"), A("new_layer"))),
        ("эксел нээгээд мөр нэмээд хадгал", S(A("open_app", app="Excel"), A("insert_row"), A("save"))),
        ("ворд нээгээд бүгдийг сонгоод хуул", S(A("open_app", app="Word"), A("select_all"), A("copy"))),
        ("бүгдийг сонгоод хуулаад шинэ файлд буулга", S(A("select_all"), A("copy"), A("new_file"), A("paste"))),
        ("хадгалаад хэвлээд цонхоо хаа", S(A("save"), A("print"), A("close_window"))),
        ("дууг 30 болгоод спотифай нээгээд тоглуул", S(A("set_volume", level=30), A("open_app", app="Spotify"), A("play_media"))),
        ("дууг хаагаад дэлгэцээ түгж", S(A("mute"), A("lock_screen"))),
        ("вайфай асаагаад хром нээ", S(A("wifi_on"), A("open_app", app="Chrome"))),
        ("блютүүт унтраагаад компьютероо унтуул", S(A("bluetooth_off"), A("sleep"))),
        ("шинэ таб нээгээд github.com руу ор", S(A("new_tab"), A("open_url", url="github.com"))),
        ("хром руу шилжээд өмнөх хуудас руу буц", S(A("switch_app", app="Chrome"), A("go_back"))),
        ("доош гүйлгээд илгээх товч дээр дар", S(A("scroll", direction="down"), A("click", target="илгээх"))),
        ("дээш гүйлгээд шинэчил", S(A("scroll", direction="up"), A("refresh"))),
        ("терминал нээгээд python гэж бич", S(A("open_app", app="Terminal"), A("type_text", text="python"))),
        ("телеграм нээгээд сайн байна уу гэж бичээд илгээх дээр дар", S(A("open_app", app="Telegram"), A("type_text", text="сайн байна уу"), A("click", target="илгээх"))),
        ("цонхоо баруун тийш наагаад ворд нээ", S(A("snap_window", side="right"), A("open_app", app="Word"))),
        ("цонхоо томосгоод дэлгэцийн зураг ав", S(A("maximize_window"), A("screenshot"))),
        ("хайчлаад шинэ таб нээгээд буулга", S(A("cut"), A("new_tab"), A("paste"))),
        ("буцаагаад хадгал", S(A("undo"), A("save"))),
        ("дахин хийгээд хадгалчих", S(A("redo"), A("save"))),
        ("vs code нээгээд кодоо форматлаад хадгал", S(A("open_app", app="VS Code"), A("format_code"), A("save"))),
        ("фигма нээгээд томруул", S(A("open_app", app="Figma"), A("zoom_in"))),
        ("премьер про нээгээд хадгал", S(A("open_app", app="Premiere Pro"), A("save"))),
        ("автокад руу шилжээд хадгалаад хаа", S(A("switch_app", app="AutoCAD"), A("save"), A("close_window"))),
        ("табаа хаагаад дараагийн таб руу шилж", S(A("close_tab"), A("next_tab"))),
        ("дууг багасгаад дараагийн дуу руу шилж", S(A("volume_down"), A("next_track"))),
        ("дууг нэмээд тоглуул", S(A("volume_up"), A("play_media"))),
        ("хуулаад буулгаад хадгал", S(A("copy"), A("paste"), A("save"))),
        ("шинэ файл үүсгээд баярлалаа гэж бичээд хадгал", S(A("new_file"), A("type_text", text="баярлалаа"), A("save"))),
        ("интернэтээс цаг агаар хайгаад доош гүйлгэ", S(A("web_search", query="цаг агаар"), A("scroll", direction="down"))),
        ("ээ хадгалаад цонхоо хаа", S(A("save"), A("close_window"))),
        ("за бүгдийг сонгоод хайчил", S(A("select_all"), A("cut"))),
        ("хром нээчихээд gmail.com руу орчих", S(A("open_app", app="Chrome"), A("open_url", url="gmail.com"))),
        ("эксел дээр багана нэмээд хадгалаач", S(A("insert_column"), A("save"))),
        ("фотошоп дээр шинэ давхарга үүсгээд хадгал", S(A("new_layer"), A("save"))),
        ("компьютероо түгжихээсээ өмнө хадгал", S(A("save"), A("lock_screen"))),
        ("дуугаа зогсоогоод спотифай хаа", S(A("pause_media"), A("close_app", app="Spotify"))),
        ("шинэ таб нээгээд монгол дуу хай", S(A("new_tab"), A("web_search", query="монгол дуу"))),
        ("цонхоо зүүн тийш наагаад эксел нээ", S(A("snap_window", side="left"), A("open_app", app="Excel"))),
    ]
    for u, obj in chains:
        add(u, obj, "chain_hard")

    # ---- unknown / refusal / incomplete ----
    for u in [
        "цай хийгээд өг", "гэрлээ асаа", "хаалгаа нээ", "маргааш юу болох вэ",
        "надад дуу дуулж өг", "энэ юу гэсэн үг вэ дээ", "ээ мэдэхгүй байна",
        "за яах вэ", "мм тэгээд яах вэ", "нөгөө юу билээ", "хөөе сонс",
        "компьютерээ угаа", "файл илгээчих" , "хэн нэгэн рүү залга",
        "цаг хэд болж байна", "өнөөдөр бороо орох уу", "намайг санаж байна уу",
        "ээ", "ммм", "за", "тийм ээ", "үгүй ээ", "баярлалаа",
        "нээ", "хаа", "хий", "болго", "яваач", "зогс",
        "програм нээ", "ямар нэг юм нээ", "тэр цонхыг яа", "үүнийг хийчих",
    ]:
        add(u, A("unknown"), "unknown_hard")
    return items




def dive_v2_extra(A, S):
    items = []

    def add(utt, obj, cat):
        items.append((utt, obj, cat))

    latin_open = {
        "Chrome": ["hrom neegeech dee", "za hrom nee", "chrome neej ugnu uu"],
        "Photoshop": ["fotoshop neegeech dee", "za photoshop nee"],
        "VS Code": ["vs code neegeech dee", "za vscode asa"],
        "Excel": ["excel neegeech dee", "za eksel nee"],
        "Blender": ["blender neegeech dee", "za blender asa"],
        "Telegram": ["telegram neegeech dee", "za telegram nee"],
        "Figma": ["figma neegeech dee", "za figma asa"],
        "Word": ["word neegeech dee", "za word nee"],
    }
    for app, utts in latin_open.items():
        for u in utts:
            add(u, A("open_app", app=app), "app_noisy")
    latin_close = {
        "Chrome": ["hrom haagaach dee", "za chrome haa"],
        "Photoshop": ["fotoshop haagaach dee", "za photoshop haa"],
        "Excel": ["excel haagaach dee", "za eksel haa"],
        "VS Code": ["vs code haagaach dee"],
        "Telegram": ["telegram haagaach dee"],
    }
    for app, utts in latin_close.items():
        for u in utts:
            add(u, A("close_app", app=app), "app_noisy")

    mixed = [
        ("Chrome browser-оо нээ", A("open_app", app="Chrome")),
        ("Photoshop app-аа асаа", A("open_app", app="Photoshop")),
        ("Excel програм нээ", A("open_app", app="Excel")),
        ("VS Code editor нээ", A("open_app", app="VS Code")),
        ("Blender 3D програм нээ", A("open_app", app="Blender")),
        ("Premiere Pro видео засварлагч нээ", A("open_app", app="Premiere Pro")),
        ("AutoCAD зургийн програм нээ", A("open_app", app="AutoCAD")),
        ("Figma дизайн програм нээ", A("open_app", app="Figma")),
        ("Telegram мессенжер нээ", A("open_app", app="Telegram")),
        ("Spotify хөгжмийн програм нээ", A("open_app", app="Spotify")),
        ("YouTube апп нээ", A("open_app", app="YouTube")),
        ("Terminal цонх нээ", A("open_app", app="Terminal")),
        ("Settings цонх нээ", A("open_app", app="Settings")),
        ("Finder цонх нээ", A("open_app", app="Finder")),
        ("Chrome browser-оо хаа", A("close_app", app="Chrome")),
        ("Photoshop app-аа хаа", A("close_app", app="Photoshop")),
        ("Excel програмыг хаа", A("close_app", app="Excel")),
        ("Word програмыг хаа", A("close_app", app="Word")),
        ("Blender програмыг хаа", A("close_app", app="Blender")),
        ("Telegram апп хаа", A("close_app", app="Telegram")),
        ("Chrome цонх руу шилж", A("switch_app", app="Chrome")),
        ("Photoshop window руу оч", A("switch_app", app="Photoshop")),
        ("Excel рүүгээ буцаад оч", A("switch_app", app="Excel")),
        ("VS Code рүүгээ буцаад оч", A("switch_app", app="VS Code")),
    ]
    for u, obj in mixed:
        add(u, obj, "app_noisy")

    more = [
        ("browser-ийн шинэ tab нээ", A("new_tab"), "window_noisy"),
        ("одоогийн tab-аа хаачих", A("close_tab"), "window_noisy"),
        ("хаасан tab-аа буцааж нээгээч", A("reopen_tab"), "window_noisy"),
        ("дараагийн tab руу шилжээч дээ", A("next_tab"), "window_noisy"),
        ("өмнөх tab руу буцаач дээ", A("previous_tab"), "window_noisy"),
        ("window-оо багасга", A("minimize_window"), "window_noisy"),
        ("window-оо томосго", A("maximize_window"), "window_noisy"),
        ("window-оо хаа", A("close_window"), "window_noisy"),
        ("цонхоо left талд наа", A("snap_window", side="left"), "window_noisy"),
        ("цонхоо right талд наа", A("snap_window", side="right"), "window_noisy"),
        ("volume-оо нэм", A("volume_up"), "system_noisy"),
        ("volume-оо багасга", A("volume_down"), "system_noisy"),
        ("volume-оо хаа", A("mute"), "system_noisy"),
        ("screenshot авчих", A("screenshot"), "system_noisy"),
        ("screen-ээ түгж", A("lock_screen"), "system_noisy"),
        ("wifi-гаа асаа", A("wifi_on"), "system_noisy"),
        ("wifi-гаа унтраа", A("wifi_off"), "system_noisy"),
        ("bluetooth-оо асаа", A("bluetooth_on"), "system_noisy"),
        ("bluetooth-оо унтраа", A("bluetooth_off"), "system_noisy"),
        ("дууг хорин тав болго", A("set_volume", level=25), "system_noisy"),
        ("дууг далан тав болго", A("set_volume", level=75), "system_noisy"),
        ("дууг тэг болго", A("set_volume", level=0), "system_noisy"),
        ("дууг зуу болго", A("set_volume", level=100), "system_noisy"),
        ("дууг тавь болго", A("set_volume", level=50), "system_noisy"),
        ("copy хийчих", A("copy"), "edit_noisy"),
        ("paste хийчих", A("paste"), "edit_noisy"),
        ("undo хийчих", A("undo"), "edit_noisy"),
        ("save хийчих", A("save"), "edit_noisy"),
        ("print хийчих", A("print"), "edit_noisy"),
        ("refresh хийчих", A("refresh"), "edit_noisy"),
        ("page-ээ доош scroll хий", A("scroll", direction="down"), "edit_noisy"),
        ("page-ээ дээш scroll хий", A("scroll", direction="up"), "edit_noisy"),
        ("zoom in хий", A("zoom_in"), "edit_noisy"),
        ("zoom out хий", A("zoom_out"), "edit_noisy"),
        ("select all хий", A("select_all"), "edit_noisy"),
        ("шинэ layer нэмээч дээ", A("new_layer"), "edit_noisy"),
        ("шинэ row нэмээч дээ", A("insert_row"), "edit_noisy"),
        ("шинэ column нэмээч дээ", A("insert_column"), "edit_noisy"),
        ("кодоо format хийчих", A("format_code"), "edit_noisy"),
        ("google-ээс монгол хоолны жор хай", A("web_search", query="монгол хоолны жор"), "web_noisy"),
        ("интернэтээс улаанбаатарын автобусны чиглэл хай", A("web_search", query="улаанбаатарын автобусны чиглэл"), "web_noisy"),
        ("вэбээс англи хэлний хичээл хайгаач", A("web_search", query="англи хэлний хичээл"), "web_noisy"),
        ("баярлалаа багшаа гэж бич", A("type_text", text="баярлалаа багшаа"), "web_noisy"),
        ("маргааш уулзъя гэж бичээч", A("type_text", text="маргааш уулзъя"), "web_noisy"),
        ("pip install гэж бич", A("type_text", text="pip install"), "web_noisy"),
        ("үргэлжлүүлэх товч дээр дараач дээ", A("click", target="үргэлжлүүлэх"), "web_noisy"),
        ("дараах товч дээр дараач дээ", A("click", target="дараах"), "web_noisy"),
        ("болсон товч дээр дарчих", A("click", target="болсон"), "web_noisy"),
        ("wikipedia.org руу орооч дээ", A("open_url", url="wikipedia.org"), "web_noisy"),
        ("google.com сайт нээ", A("open_url", url="google.com"), "web_noisy"),
    ]
    for u, obj, cat in more:
        add(u, obj, cat)

    chains = [
        ("хром нээгээд wikipedia.org руу ор", S(A("open_app", app="Chrome"), A("open_url", url="wikipedia.org"))),
        ("шинэ таб нээгээд google.com руу ор", S(A("new_tab"), A("open_url", url="google.com"))),
        ("ворд нээгээд шинэ файл үүсгэ", S(A("open_app", app="Word"), A("new_file"))),
        ("эксел нээгээд хадгал", S(A("open_app", app="Excel"), A("save"))),
        ("блендер нээгээд хадгалаад хаа", S(A("open_app", app="Blender"), A("save"), A("close_window"))),
        ("фотошоп руу шилжээд шинэ давхарга үүсгэ", S(A("switch_app", app="Photoshop"), A("new_layer"))),
        ("бүгдийг сонгоод хуулаад буулга", S(A("select_all"), A("copy"), A("paste"))),
        ("хуулаад буулга", S(A("copy"), A("paste"))),
        ("хадгалаад хэвлээд хаа", S(A("save"), A("print"), A("close_window"))),
        ("дууг 40 болгоод тоглуул", S(A("set_volume", level=40), A("play_media"))),
        ("спотифай нээгээд тоглуул", S(A("open_app", app="Spotify"), A("play_media"))),
        ("юүтүб нээгээд түр зогсоо", S(A("open_app", app="YouTube"), A("pause_media"))),
        ("цонхоо багасгаад хром нээ", S(A("minimize_window"), A("open_app", app="Chrome"))),
        ("дэлгэцийн зураг аваад хадгал", S(A("screenshot"), A("save"))),
        ("терминал нээгээд git log гэж бич", S(A("open_app", app="Terminal"), A("type_text", text="git log"))),
        ("доош гүйлгээд нэвтрэх товч дээр дар", S(A("scroll", direction="down"), A("click", target="нэвтрэх"))),
        ("хайгаад нийлбэр гэж бич", S(A("find"), A("type_text", text="нийлбэр"))),
        ("буцаагаад дахин хийгээд хадгал", S(A("undo"), A("redo"), A("save"))),
        ("вайфай унтраагаад блютүүт унтраа", S(A("wifi_off"), A("bluetooth_off"))),
        ("компьютероо дахин ачаал", None),
    ]
    for u, obj in chains:
        if obj is None:
            continue
        add(u, obj, "chain_hard")

    for u in [
        "энэ файлыг имэйлээр явуул", "зураг зурж өг", "дуу бичиж өг", "орчуулж өгөөч",
        "надад хоол захиал", "маргаашийн хурлыг сануул", "хэн залгасан бэ",
        "юу хийх вэ", "яаж хийх вэ", "болох уу", "тийм үү", "за за",
        "нөгөөхийг нь", "тэрнийг", "үүнийг", "хийгээдэх", "явуул",
    ]:
        add(u, A("unknown"), "unknown_hard")
    for phrase in ("word ruu shiljeed bugdiig huul", "ворд руу шилжээд бүгдийг хуул"):
        add(phrase, S(A("switch_app", app="Word"), A("select_all"), A("copy")), "chain")
    for phrase in ("excel ruu orood huulsnaa buulgaad hadgal", "эксел рүү шилжээд хуулснаа буулгаад хадгал"):
        add(phrase, S(A("switch_app", app="Excel"), A("paste"), A("save")), "chain")
    for phrase in ("photoshop ruu shiljeed shine davharga uusgeed buulga", "фотошоп руу шилжээд шинэ давхарга үүсгээд буулга"):
        add(phrase, S(A("switch_app", app="Photoshop"), A("new_layer"), A("paste")), "chain")
    for phrase in ("word ruu shiljeed suuliin uildlee butsaagaad hadgal", "ворд руу шилжээд сүүлийн үйлдлээ буцаагаад хадгал"):
        add(phrase, S(A("switch_app", app="Word"), A("undo"), A("save")), "chain")
    for phrase in ("excel ruu shiljeed hadgalaad hevle", "эксел рүү шилжээд хадгалаад хэвлэ"):
        add(phrase, S(A("switch_app", app="Excel"), A("save"), A("print")), "chain")
    for phrase in ("bugdiig songood huulaad tsonhoo jijigruul", "бүгдийг сонгоод хуулаад цонхоо жижигрүүл"):
        add(phrase, S(A("select_all"), A("copy"), A("minimize_window")), "chain")
    for phrase in ("hadgalaad tsonhoo jijigruuleed chrome nee", "хадгалаад цонхоо жижигрүүлээд хром нээ"):
        add(phrase, S(A("save"), A("minimize_window"), A("open_app", app="Chrome")), "chain")
    for phrase in ("duu tur zogsoogood 25 huvi bolgo", "дууг түр зогсоогоод 25 хувь болго"):
        add(phrase, S(A("pause_media"), A("set_volume", level=25)), "chain")
    for phrase in ("duug 35 huvid taaruulaad togluul", "дууны түвшнийг 35 хувьд тааруулаад тоглуул"):
        add(phrase, S(A("set_volume", level=35), A("play_media")), "chain")
    for phrase in ("chrome ruu shiljeed dooshoo guilge", "хром руу шилжээд доошоо гүйлгэ"):
        add(phrase, S(A("switch_app", app="Chrome"), A("scroll", direction="down")), "chain")
    for phrase in ("deeshee guilgeed delgetsiin zurag av", "дээшээ гүйлгээд дэлгэцийн зураг ав"):
        add(phrase, S(A("scroll", direction="up"), A("screenshot")), "chain")
    for phrase in ("suuliin uildlee dahin hiigeed hadgalaad hevle", "сүүлийн үйлдлээ дахин хийгээд хадгалаад хэвлэ"):
        add(phrase, S(A("redo"), A("save"), A("print")), "chain")
    return items


def build_train(eval_rows: list):
    eval_norm = {normalize(r["messages"][1]["content"]) for r in eval_rows}
    stats = {"dive_candidates": 0, "lens_candidates": 0, "dropped_dup": 0, "dropped_eval_overlap": 0}
    dive = build_dive()
    lens = build_lens()
    v1_dive, v1_lens = len(dive), len(lens)
    dive = dive + [(harmonize(u.strip()), obj, cat) for u, obj, cat in dive_v2_items(A, S) + dive_v2_extra(A, S)]
    lens = lens + list(LENS_V2) + [
        ("Repeat All Item Labels", "Бүх зүйлийн шошгыг давтах", "Excel"),
        ("Do Not Repeat Item Labels", "Зүйлийн шошгыг давтахгүй байх", "Excel"),
        ("Show in Compact Form", "Хураангуй хэлбэрээр харуулах", "Excel"),
        ("Show in Outline Form", "Тойм хэлбэрээр харуулах", "Excel"),
        ("Show in Tabular Form", "Хүснэгт хэлбэрээр харуулах", "Excel"),
        ("Insert Blank Line after Each Item", "Зүйл бүрийн ард хоосон мөр оруулах", "Excel"),
        ("Remove Blank Line after Each Item", "Зүйл бүрийн арын хоосон мөрийг арилгах", "Excel"),
        ("Defer Layout Update", "Байршлын шинэчлэлтийг хойшлуулах", "Excel"),
        ("Preserve cell formatting on update", "Шинэчлэх үед нүдний форматыг хадгалах", "Excel"),
        ("Autofit column widths on update", "Шинэчлэх үед баганын өргөнийг автоматаар тохируулах", "Excel"),
        ("Show items with no data", "Өгөгдөлгүй зүйлсийг харуулах", "Excel"),
        ("Refresh data when opening the file", "Файл нээх үед өгөгдлийг шинэчлэх", "Excel"),
        ("Rows to repeat at top", "Хуудас бүрийн дээд хэсэгт давтах мөрүүд", "Excel"),
        ("Columns to repeat at left", "Хуудас бүрийн зүүн талд давтах баганууд", "Excel"),
        ("Set Print Area", "Хэвлэх мужийг тохируулах", "Excel"),
        ("Clear Print Area", "Хэвлэх мужийн тохиргоог арилгах", "Excel"),
        ("Keep with next", "Дараагийн догол мөртэй нэг хуудсанд байлгах", "Word"),
        ("Keep lines together", "Догол мөрийн бүх мөрийг нэг хуудсанд байлгах", "Word"),
        ("Page break before", "Өмнө нь хуудас таслах", "Word"),
        ("Suppress line numbers", "Мөрийн дугаарыг нуух", "Word"),
        ("Don't hyphenate", "Үгийг үеэр таслахгүй байх", "Word"),
        ("Different First Page", "Эхний хуудсыг өөрөөр тохируулах", "Word"),
        ("Different Odd & Even Pages", "Сондгой, тэгш хуудсыг ялгаатай тохируулах", "Word"),
        ("Link to Previous", "Өмнөх хэсэгтэй холбох", "Word"),
        ("Allow row to break across pages", "Хүснэгтийн мөрийг хуудас дамнуулан хуваахыг зөвшөөрөх", "Word"),
        ("Repeat Header Rows", "Гарчгийн мөрүүдийг давтах", "Word"),
        ("Convert Text to Table", "Бичвэрийг хүснэгт болгох", "Word"),
        ("Convert Table to Text", "Хүснэгтийг бичвэр болгох", "Word"),
        ("Distribute Rows", "Мөрийн өндрийг тэнцүүлэх", "Word"),
        ("Distribute Columns", "Баганын өргөнийг тэнцүүлэх", "Word"),
        ("Update page numbers only", "Зөвхөн хуудасны дугаарыг шинэчлэх", "Word"),
        ("Update entire table", "Агуулгын хүснэгтийг бүхэлд нь шинэчлэх", "Word"),
    ]
    stats["v1_dive_candidates"] = v1_dive
    stats["v1_lens_candidates"] = v1_lens
    stats["dive_candidates"] = len(dive)
    stats["lens_candidates"] = len(lens)
    seen = set()
    dive_rows, lens_rows = [], []
    for utt, obj, cat in dive:
        key = normalize(utt)
        if key in eval_norm:
            stats["dropped_eval_overlap"] += 1
            continue
        if ("rainydive", key) in seen:
            stats["dropped_dup"] += 1
            continue
        seen.add(("rainydive", key))
        dive_rows.append({"product": "rainydive", "category": cat, **chatml(DIVE_SYSTEM, utt, dumps(obj))})
    for en, mn, app in lens:
        key = normalize(en)
        if key in eval_norm:
            stats["dropped_eval_overlap"] += 1
            continue
        if ("rainylens", key) in seen:
            stats["dropped_dup"] += 1
            continue
        seen.add(("rainylens", key))
        lens_rows.append({"product": "rainylens", "category": app, **chatml(LENS_SYSTEM, en, mn)})
    rng = random.Random(SEED)
    rng.shuffle(dive_rows)
    rng.shuffle(lens_rows)
    rows = dive_rows + lens_rows
    rng.shuffle(rows)
    stats["dive_kept"] = len(dive_rows)
    stats["lens_kept"] = len(lens_rows)
    return rows, stats


def read_jsonl(path: Path) -> list:
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{n}: invalid JSON: {exc}")
    return rows


def validate(train: list, eval_rows: list) -> dict:
    errors = []
    dive_n = lens_n = 0
    seen_exact, seen_norm = set(), set()
    dup_exact = dup_norm = 0
    token_examples = 0

    for i, row in enumerate(train):
        msgs = row.get("messages")
        if not isinstance(msgs, list) or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
            errors.append(f"train[{i}]: bad ChatML roles")
            continue
        if not all(isinstance(m.get("content"), str) and m["content"].strip() for m in msgs):
            errors.append(f"train[{i}]: empty content")
            continue
        user, ans = msgs[1]["content"], msgs[2]["content"]
        product = row.get("product")
        if (product, user) in seen_exact:
            dup_exact += 1
        if (product, normalize(user)) in seen_norm:
            dup_norm += 1
        seen_exact.add((product, user))
        seen_norm.add((product, normalize(user)))
        if product == "rainydive":
            dive_n += 1
            if msgs[0]["content"] != DIVE_SYSTEM:
                errors.append(f"train[{i}]: unexpected RainyDive system prompt")
            for e in validate_dive_json(ans):
                errors.append(f"train[{i}] ({user!r}): {e}")
        elif product == "rainylens":
            lens_n += 1
            if msgs[0]["content"] != LENS_SYSTEM:
                errors.append(f"train[{i}]: unexpected Rainy Lens system prompt")
            miss = missing_tokens(user, ans)
            if protected_tokens(user):
                token_examples += 1
            if miss:
                errors.append(f"train[{i}] ({user!r}): missing tokens {miss}")
            if not re.search(r"[\u0400-\u04FF]", ans) and ans not in LATIN_OK and not ans.startswith("#"):
                errors.append(f"train[{i}] ({user!r}): answer has no Cyrillic")
        else:
            errors.append(f"train[{i}]: unknown product {product!r}")

    if dup_exact or dup_norm:
        errors.append(f"duplicates: exact={dup_exact}, normalized={dup_norm}")
    if len(train) < 600:
        errors.append(f"train set too small: {len(train)} < 600")
    if dive_n < 300 or lens_n < 300:
        errors.append(f"need >=300 per product, got dive={dive_n}, lens={lens_n}")

    ev_dive = [r for r in eval_rows if r.get("product") == "rainydive"]
    ev_lens = [r for r in eval_rows if r.get("product") == "rainylens"]
    if len(eval_rows) != 40 or len(ev_dive) != 20 or len(ev_lens) != 20:
        errors.append(f"eval must be 40 cases (20+20), got {len(eval_rows)} ({len(ev_dive)}+{len(ev_lens)})")
    ids = [r.get("id") for r in eval_rows]
    if len(set(ids)) != len(ids):
        errors.append("duplicate eval ids")
    for r in ev_dive:
        for e in validate_dive_json(dumps(r.get("expected"))):
            errors.append(f"eval {r.get('id')}: {e}")
        if [m.get("role") for m in r["messages"]] != ["system", "user"]:
            errors.append(f"eval {r.get('id')}: eval messages must be system+user only")
    for r in ev_lens:
        if not r.get("reference"):
            errors.append(f"eval {r.get('id')}: missing reference")
        for t in r.get("required_tokens", []):
            if t not in r.get("reference", ""):
                errors.append(f"eval {r.get('id')}: reference lost token {t}")
        for t in protected_tokens(r["messages"][1]["content"]):
            if t not in r.get("required_tokens", []):
                errors.append(f"eval {r.get('id')}: required_tokens missing {t}")

    train_exact = {(r["product"], r["messages"][1]["content"]) for r in train}
    train_norm_any = {normalize(r["messages"][1]["content"]) for r in train}
    overlap_exact = overlap_norm = 0
    eval_seen = set()
    for r in eval_rows:
        user = r["messages"][1]["content"]
        if (r["product"], user) in train_exact:
            overlap_exact += 1
        if normalize(user) in train_norm_any:
            overlap_norm += 1
        if normalize(user) in eval_seen:
            errors.append(f"duplicate eval input: {user!r}")
        eval_seen.add(normalize(user))
    if overlap_exact or overlap_norm:
        errors.append(f"train/eval overlap: exact={overlap_exact}, normalized={overlap_norm}")

    dive_actions, dive_cats = {}, {}
    noisy = chained = 0
    for r in train:
        if r["product"] != "rainydive":
            continue
        obj = json.loads(r["messages"][2]["content"])
        acts = [s["action"] for s in obj["steps"]] if "steps" in obj else [obj["action"]]
        chained += "steps" in obj
        dive_cats[r["category"]] = dive_cats.get(r["category"], 0) + 1
        for a in acts:
            dive_actions[a] = dive_actions.get(a, 0) + 1
        if re.search(r"[A-Za-z]", r["messages"][1]["content"]):
            noisy += 1
    lens_by_app = {}
    for r in train:
        if r["product"] == "rainylens":
            lens_by_app[r["category"]] = lens_by_app.get(r["category"], 0) + 1

    return {
        "ok": not errors,
        "errors": errors,
        "train_total": len(train),
        "train_rainydive": dive_n,
        "train_rainylens": lens_n,
        "train_duplicates_exact": dup_exact,
        "train_duplicates_normalized": dup_norm,
        "train_eval_overlap_exact": overlap_exact,
        "train_eval_overlap_normalized": overlap_norm,
        "eval_total": len(eval_rows),
        "eval_rainydive": len(ev_dive),
        "eval_rainylens": len(ev_lens),
        "lens_train_examples_with_protected_tokens": token_examples,
        "dive_chained_examples": chained,
        "dive_examples_with_latin": noisy,
        "dive_by_category": dict(sorted(dive_cats.items())),
        "dive_action_distribution": dict(sorted(dive_actions.items())),
        "lens_by_app": dict(sorted(lens_by_app.items())),
    }


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate existing files without rewriting")
    ap.add_argument("--train", type=Path, default=TRAIN_PATH)
    ap.add_argument("--eval", type=Path, default=EVAL_PATH)
    args = ap.parse_args()

    build_stats = None
    if args.check:
        train = read_jsonl(args.train)
        eval_rows = read_jsonl(args.eval)
    else:
        eval_rows = build_eval()
        train, build_stats = build_train(eval_rows)
        write_jsonl(args.train, train)
        write_jsonl(args.eval, eval_rows)

    report = validate(train, eval_rows)
    if build_stats:
        report["build"] = build_stats
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        print("VALIDATION FAILED", file=sys.stderr)
        return 1
    print(f"OK: {report['train_total']} train ({report['train_rainydive']} RainyDive + "
          f"{report['train_rainylens']} Rainy Lens), {report['eval_total']} eval, 0 duplicates, 0 overlap")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
