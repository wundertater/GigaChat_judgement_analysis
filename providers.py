"""Клиенты GigaChat и Tooken. Тексты ключей не записываются в результаты."""
import getpass
import json
import os
import ssl
import time
import uuid
from pathlib import Path
from runpy import run_path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener


TOKEN_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_key(name="GIGACHAT_CREDENTIALS"):
    key = os.getenv(name)
    if not key:
        settings = Path(__file__).with_name("api_keys.py")
        if settings.is_file():
            # Читаем локальный файл без создания байткода с копией ключей.
            key = run_path(str(settings)).get("API_KEYS", {}).get(name)
    if not key:
        key = getpass.getpass("Вставьте {} и нажмите Enter (ввод скрыт): ".format(name))
    key = key.strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise ValueError("Проверьте, что ключ {} скопирован целиком.".format(name))
    return key


class GigaChat:
    def __init__(self, cert_path, model, max_tokens=None, temperature=0.7):
        self.temperature = temperature
        self.expires = 0
        self.model = model
        self.max_tokens = max_tokens
        context = ssl.create_default_context()
        context.load_verify_locations(cafile=str(cert_path))
        self.http = build_opener(HTTPSHandler(context=context), NoRedirect())
        self.token = None

    def post(self, address, data, headers):
        request = Request(address, data=data, headers=dict(headers, Accept="application/json"))
        try:
            with self.http.open(request, timeout=75) as response:
                return json.load(response)
        except HTTPError as error:
            stage = "получении токена" if address == TOKEN_URL else "запросе к модели"
            hints = {400: "Проверьте параметры запроса.", 401: "Проверьте Authorization Key.",
                     402: "Проверьте остаток токенов в личном кабинете.",
                     403: "Проверьте доступ к модели в своём проекте.",
                     429: "Достигнут лимит запросов. Попробуйте позже."}
            raise RuntimeError("HTTP {} при {}. {}".format(
                error.code, stage, hints.get(error.code, "Проверьте доступность сервиса."))) from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError("Не удалось подключиться к GigaChat: {}".format(error.reason if isinstance(error, URLError) else error)) from error

    def authorize(self, key):
        result = self.post(TOKEN_URL, b"scope=GIGACHAT_API_PERS", {
            "Content-Type": "application/x-www-form-urlencoded",
            "RqUID": str(uuid.uuid4()), "Authorization": "Basic " + key})
        self.token = result["access_token"]
        self.expires = result["expires_at"] / 1000
        self.credentials = key

    def judge(self, messages):
        if time.time() >= self.expires - 60:
            self.authorize(self.credentials)
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        response = self.post(CHAT_URL, json.dumps(payload).encode("utf-8"), {
            "Content-Type": "application/json", "Authorization": "Bearer " + self.token})
        choice = response["choices"][0]
        return {"model": response.get("model", self.model), "reply": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"), "usage": response.get("usage")}
