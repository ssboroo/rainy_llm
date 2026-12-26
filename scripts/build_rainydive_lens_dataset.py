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
    r"(?<![A-Za-z])(?:(?:Ctrl|Cmd|Command|Alt|Option|Shift|Win|Fn)\+)+(?:[A-Za-z0-9]+|\[|\]|\+|=|-|,|\.|/|`)?"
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


def build_train(eval_rows: list):
    eval_norm = {normalize(r["messages"][1]["content"]) for r in eval_rows}
    stats = {"dive_candidates": 0, "lens_candidates": 0, "dropped_dup": 0, "dropped_eval_overlap": 0}
    dive = build_dive()
    lens = build_lens()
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
