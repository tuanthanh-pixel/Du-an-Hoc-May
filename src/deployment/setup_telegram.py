"""Interactive E12b setup for a dedicated Telegram bot. Run in a private terminal."""
import argparse
import getpass
from http.client import HTTPSConnection, HTTPException
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import warnings

from src.deployment.build_site import build
from src.paths import ROOT


def telegram(token, method):
    connection = HTTPSConnection("api.telegram.org", timeout=15)
    try:
        connection.request("POST", f"/bot{token}/{method}", body=b"")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("Telegram từ chối. Kiểm tra token mới và kết nối mạng.")
        return json.loads(response.read())["result"]
    finally:
        connection.close()


def find_chat(updates, command):
    chats = {}
    for update in updates:
        message = update.get("message", {})
        chat = message.get("chat", {})
        if (message.get("text", "").strip() == command and not message.get("forward_origin")
                and chat.get("type") in ("private", "group", "supergroup")):
            chats[chat["id"]] = chat
    if len(chats) != 1:
        raise ValueError("Chưa xác định được duy nhất một nơi nhận. Hãy chạy lại và gửi đúng lệnh.")
    return next(iter(chats.values()))


def configure():
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("Cần chạy trong cửa sổ dòng lệnh riêng.")
    wrangler = shutil.which("wrangler.cmd" if os.name == "nt" else "wrangler")
    if not wrangler:
        raise ValueError("Thiếu Wrangler.")
    build(ROOT / "runs/e11c/E11c_inputs.zip")
    print("Chỉ dùng bot riêng cho Canh Rừng. Thu hồi token từng chia sẻ trước khi tiếp tục.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        token = getpass.getpass("Token MỚI từ BotFather (ẩn khi nhập): ").strip()
    if not re.fullmatch(r"[0-9]{5,16}:[A-Za-z0-9_-]{25,100}", token):
        raise ValueError("Token không đúng định dạng.")
    bot = telegram(token, "getMe")["username"]
    if telegram(token, "getWebhookInfo").get("url"):
        raise ValueError("Bot đang có webhook. Hãy dùng bot riêng, chưa gắn dịch vụ khác.")
    command = f"/start@{bot} {secrets.token_hex(6)}"
    print(f"Nhắn riêng cho @{bot} hoặc thêm bot vào nhóm nhận cảnh báo, rồi gửi đúng dòng sau")
    print(command)
    input("Khi đã gửi lệnh trong Telegram, nhấn Enter để xác định nơi nhận. ")
    chat = find_chat(telegram(token, "getUpdates"), command)
    name = chat.get("title") or chat.get("first_name") or chat["type"]
    label = "".join(c for c in name if c.isprintable())[:60] + f" (…{str(chat['id'])[-4:]})"
    print(f"Bot @{bot} → {label} · {chat['type']} · ID {chat['id']}")
    print("Sẽ cập nhật nơi nhận, thay mã vận hành và phát hành lại canh-rung.pages.dev.")
    if input("Đúng nơi nhận? Gõ OK để tiếp tục. ").strip() != "OK":
        return
    key = "cr_" + secrets.token_urlsafe(32)
    payload = json.dumps({"TELEGRAM_BOT_TOKEN": token, "TELEGRAM_CHAT_ID": str(chat["id"]),
                          "TELEGRAM_LABEL": label, "OPERATOR_KEY": key})
    flags = ["--project-name", "canh-rung", "--profile", "canh-rung"]
    env = dict(os.environ, WRANGLER_LOG="error", WRANGLER_LOG_SANITIZE="true",
               CLOUDFLARE_ACCOUNT_ID="411f92612b3bfd1cbefdf9404e0c632b")
    upload = subprocess.run([wrangler, "pages", "secret", "bulk", *flags], input=payload.encode(),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT, env=env)
    if upload.returncode:
        raise ValueError("Không cập nhật được secrets. Kiểm tra hồ sơ Wrangler canh-rung.")
    print("Đã lưu secrets. Lưu riêng mã vận hành dưới đây, không chụp hoặc gửi qua chat.")
    print(key, flush=True)
    deploy = subprocess.run([wrangler, "pages", "deploy", "runs/e11d/site", "--branch", "main", *flags],
                            cwd=ROOT, env=env)
    if deploy.returncode:
        raise ValueError("Chưa phát hành được. Xem lệnh phát hành lại trong docs/deployment/telegram.md.")
    print("Mở https://canh-rung.pages.dev/ → Telegram → nhập mã vận hành → Gửi tin thử.")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        configure()
    except (OSError, HTTPException, KeyError, ValueError, getpass.GetPassWarning, EOFError, KeyboardInterrupt) as exc:
        # Never include the Telegram URL, token, response body or subprocess stdin in diagnostics.
        sys.exit(str(exc) if type(exc) is ValueError else "Thiết lập bị gián đoạn. Kiểm tra mạng và terminal.")


if __name__ == "__main__":
    main()
