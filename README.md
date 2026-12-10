<div align="center">

# 👤 FaceID-PAM

**Аутентификация по лицу для Linux (SDDM, `sudo`, `su`, `hyprlock`, `polkit`, `kde`) на базе InsightFace (`buffalo_l`)**

![Linux PAM](https://img.shields.io/badge/Linux-PAM-FCC624?logo=linux&logoColor=black)
![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![InsightFace](https://img.shields.io/badge/Model-InsightFace%20buffalo__l-6C63FF)
![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20CPU%20%2F%20CUDA-005CED)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## ✨ Возможности

- **Точное распознавание ArcFace (`buffalo_l`)** — нормированные эмбеддинги, сглаживание по скользящему окну и поддержка нескольких образцов на пользователя (разное освещение, очки и т.д.).
- **Автоинтеграция в PAM** — `sddm`, `sudo`, `su`, `su-l`, `hyprlock`, `polkit-1`, `kde`, `swaylock`, `vlock`, `login` (автодетект + поддержка `/usr/lib/pam.d` на Arch Linux).
- **Безопасный fallback (fail-closed)** — подключается как `auth sufficient pam_exec.so`: при ошибке, таймауте или нераспознанном лице PAM сразу переходит на обычный ввод пароля.
- **Мгновенный пропуск без загрузки нейросети** для SSH / удалённых сессий, закрытой крышки ноутбука и пользователей без записанного лица.
- **Оффлайн-работа в SDDM** — модель предзагружается в `/opt/faceid-pam/models`, а Python-окружение полностью изолировано в `/opt/faceid-pam/venv` (через `uv` или `venv`).
- **Обнаружение конфликта с Howdy** — установщик предупредит об активных правилах Howdy и предложит аккуратно отключить их с сохранением бэкапов.
- **Полный откат одной командой** — `sudo faceid-pam uninstall`.

---

## ⚡ Установка одной командой

```bash
curl -fsSL https://raw.githubusercontent.com/shishka59/face-id-pam/main/install.sh | sudo bash
```

### Варианты с флагами

```bash
# С ускорением CUDA (NVIDIA GPU) и автоотключением конфликтующего Howdy:
curl -fsSL https://raw.githubusercontent.com/shishka59/face-id-pam/main/install.sh | sudo bash -s -- --gpu --disable-howdy

# Только для выбранных сервисов (без интерактивных вопросов):
curl -fsSL https://raw.githubusercontent.com/shishka59/face-id-pam/main/install.sh | sudo bash -s -- --services "sddm sudo hyprlock polkit-1" -y
```

### Локальная установка из репозитория

```bash
git clone https://github.com/shishka59/face-id-pam.git
cd face-id-pam
sudo ./install.sh
```

> **После установки обязательно проверьте `sudo` в новом окне терминала**, не закрывая текущее:
> ```bash
> sudo -k && sudo true
> ```

---

## 🛠 Управление (`faceid-pam`)

| Команда | Описание |
|---------|----------|
| `sudo faceid-pam enroll <user>` | Записать 5 эталонных снимков лица с веб-камеры |
| `sudo faceid-pam enroll <user> --append` | Добавить ещё образцов (например, в темноте или в очках) |
| `sudo faceid-pam import-photos <user> <dir>` | Импортировать эталонные фото из папки |
| `sudo faceid-pam import-xlsx <user> <op> <dir>` | Импорт из формата исходного `run.py` (`фото.zip` + `*.xlsx`) |
| `sudo faceid-pam test [user]` | Проверить распознавание в реальном времени с выводом score |
| `sudo faceid-pam cameras` | Показать доступные видеоустройства `/dev/video*` |
| `sudo faceid-pam list` | Список пользователей с сохранёнными лицами |
| `sudo faceid-pam remove <user>` | Удалить данные лица пользователя |
| `sudo faceid-pam status` | Показать статус установки и интегрированных PAM-сервисов |
| `sudo faceid-pam uninstall` | Полностью удалить `faceid-pam` и откатить изменения PAM |

Просмотр логов аутентификации:

```bash
journalctl -t faceid-pam -n 20
```

---

## ⚙️ Конфигурация

Все настройки хранятся в `/etc/faceid-pam/config.env`:

| Параметр | По умолчанию | Описание |
|----------|--------------|----------|
| `CAMERA` | `auto` | Камера (`auto`, индекс `0`, или путь `/dev/video0`) |
| `THRESHOLD` | `0.50` | Порог косинусного сходства (`0.45` мягче — `0.60` строже) |
| `TIMEOUT` | `5.0` | Макс. время ожидания в секундах до перехода на пароль |
| `HOLD_SECONDS` | `0.5` | Сколько секунд лицо должно удерживаться в кадре |
| `MIN_HITS` | `3` | Минимум совпадений из последних 5 кадров |
| `DET_SIZE` | `320` | Размер входа детектора (`320` быстрее, `640` дальше/точнее) |
| `PROVIDER` | `cpu` | `cpu` (быстрый холодный старт) или `cuda` (NVIDIA GPU) |
| `ABORT_IF_LID_CLOSED` | `1` | Пропускать камеру при закрытой крышке ноутбука |
| `SKIP_SERVICES` | `sshd,system-remote-login,remote` | Сервисы, где FaceID всегда отключён |

---

## 🧩 Как это работает

```text
PAM (sddm / sudo / hyprlock / polkit-1 / su)
  │
  ▼
auth sufficient pam_exec.so quiet /opt/faceid-pam/pam-auth
  │
  ├─► SSH / закрыта крышка / нет эмбеддинга ──► exit 1 (<20 мс) ──► ввод пароля
  │
  └─► Камера + InsightFace (detection + recognition)
        ├─► Косинусное сходство >= THRESHOLD (3/5 кадров) ──► exit 0 ──► Вход разрешён
        └─► Таймаут / чужое лицо / ошибка                 ──► exit 1 ──► Вход по паролю
```

### Структура проекта

```text
face-id-pam/
├── install.sh       # Установщик / интегратор PAM / деинсталлятор
├── pam_faceid.py    # Headless PAM-модуль и CLI-утилита
├── run.py           # Исходный прототип с окном OpenCV
├── LICENSE          # Лицензия MIT
└── README.md
```

---

## ⚠️ Безопасность и нюансы

- **Нет защиты от фото/видео (liveness):** обычная RGB веб-камера без ИК-сенсора или 3D-сканера может сработать на качественное фото или видео с экрана телефона. Учитывайте это для `sudo` и экрана входа.
- **SSH не затрагивается:** `sshd` и `system-remote-login` принципиально исключены из интеграции и дополнительно блокируются внутри самого скрипта.
- **KWallet / GNOME Keyring:** при входе в SDDM по лицу система не получает ваш пароль, поэтому связка ключей может запросить его отдельно после входа (стандартное поведение PAM).
- **Права доступа:** скрипт, модель, конфиг и эмбеддинги принадлежат `root:root` — обычный пользователь не может подменить бинарник или подложить своё лицо.

---

## 📄 Лицензия

Проект распространяется под лицензией **MIT** — подробности в файле [LICENSE](LICENSE).

