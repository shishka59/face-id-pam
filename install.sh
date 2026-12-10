#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# FaceID-PAM Installer (InsightFace buffalo_l -> Linux PAM)
# Supports both local execution (sudo ./install.sh) and one-command remote install:
#   curl -fsSL https://raw.githubusercontent.com/shishka59/face-id-pam/main/install.sh | sudo bash
# ==============================================================================

REPO_RAW_URL="${FACEID_REPO_URL:-https://raw.githubusercontent.com/shishka59/face-id-pam/main}"

INSTALL_DIR="/opt/faceid-pam"
CONFIG_DIR="/etc/faceid-pam"
CONFIG_FILE="${CONFIG_DIR}/config.env"
EMBEDDINGS_DIR="${CONFIG_DIR}/embeddings"
BACKUP_ROOT="${CONFIG_DIR}/pam-backups"
CLI_BIN="/usr/local/bin/faceid-pam"
PAM_WRAPPER="${INSTALL_DIR}/pam-auth"
PAM_LINE="auth sufficient pam_exec.so quiet ${PAM_WRAPPER}"
MARKER_BEGIN="# faceid-pam-begin"
MARKER_END="# faceid-pam-end"

SCRIPT_PATH="${BASH_SOURCE[0]:-}"
SCRIPT_DIR=""
if [[ -n "${SCRIPT_PATH}" && -f "${SCRIPT_PATH}" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
fi

TMP_WORK_DIR=""
cleanup() {
    if [[ -n "${TMP_WORK_DIR}" && -d "${TMP_WORK_DIR}" ]]; then
        rm -rf "${TMP_WORK_DIR}"
    fi
}
trap cleanup EXIT

# Default candidate PAM services (never includes sshd / system-remote-login!)
DEFAULT_SERVICES=(sddm sudo su su-l hyprlock polkit-1 kde swaylock vlock login)

# CLI options
ACTION="install"
USE_GPU=0
AUTO_YES=0
DISABLE_HOWDY=""
CUSTOM_SERVICES=""
CAMERA="auto"
THRESHOLD="0.50"
TIMEOUT="5.0"
HOLD_SECONDS="0.5"
PYTHON_VER="3.12"
SKIP_ENROLL=0

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

info()  { printf "${CYAN}[*]${NC} %s\n" "$*"; }
ok()    { printf "${GREEN}[OK]${NC} %s\n" "$*"; }
warn()  { printf "${YELLOW}[!]${NC} %s\n" "$*"; }
err()   { printf "${RED}[ERR]${NC} %s\n" "$*" >&2; }

usage() {
    local prog="${SCRIPT_PATH:-install.sh}"
    cat <<EOF
Использование:
  sudo "${prog}" [опции]
  curl -fsSL ${REPO_RAW_URL}/install.sh | sudo bash -s -- [опции]

Опции:
  --uninstall               Полностью удалить faceid-pam и убрать правила из /etc/pam.d
  --status                  Показать статус установки и PAM-интеграции
  --services "LIST"         Список PAM-сервисов через пробел
                            (по умолчанию автодетект из: ${DEFAULT_SERVICES[*]})
  --gpu                     Установить onnxruntime-gpu и включить CUDAExecutionProvider
  --camera VAL              Камера: auto, 0, /dev/video0 и т.д. (по умолчанию: auto)
  --threshold VAL           Порог схожести 0.45..0.60 (по умолчанию: 0.50)
  --timeout VAL             Таймаут в секундах (по умолчанию: 5.0)
  --hold VAL                Время удержания лица в секундах (по умолчанию: 0.5)
  --disable-howdy           Закомментировать существующие строки howdy в /etc/pam.d
  --keep-howdy              Не трогать строки howdy в /etc/pam.d
  --skip-enroll             Не запускать запись лица в конце установки
  -y, --yes                 Без интерактивных вопросов
  -h, --help                Показать эту справку

Примеры:
  curl -fsSL ${REPO_RAW_URL}/install.sh | sudo bash
  curl -fsSL ${REPO_RAW_URL}/install.sh | sudo bash -s -- --gpu --disable-howdy
  sudo "${prog}" --services "sddm sudo hyprlock polkit-1" --disable-howdy
  sudo "${prog}" --uninstall
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --uninstall)      ACTION="uninstall"; shift ;;
        --status)         ACTION="status"; shift ;;
        --services)       CUSTOM_SERVICES="$2"; shift 2 ;;
        --gpu)            USE_GPU=1; shift ;;
        --camera)         CAMERA="$2"; shift 2 ;;
        --threshold)      THRESHOLD="$2"; shift 2 ;;
        --timeout)        TIMEOUT="$2"; shift 2 ;;
        --hold)           HOLD_SECONDS="$2"; shift 2 ;;
        --python)         PYTHON_VER="$2"; shift 2 ;;
        --disable-howdy)  DISABLE_HOWDY="yes"; shift ;;
        --keep-howdy)     DISABLE_HOWDY="no"; shift ;;
        --skip-enroll)    SKIP_ENROLL=1; shift ;;
        -y|--yes)         AUTO_YES=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                err "Неизвестный параметр: $1"; usage; exit 1 ;;
    esac
done

require_root() {
    if [[ "${EUID}" -ne 0 ]]; then
        err "Запустите скрипт с правами root (через sudo)."
        exit 1
    fi
}

download_file() {
    local url="$1"
    local dst="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "${url}" -o "${dst}"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "${dst}" "${url}"
    else
        err "Для удалённой установки требуется curl или wget."
        exit 1
    fi
}

is_forbidden_service() {
    case "$1" in
        sshd|system-remote-login|remote|system-auth|common-auth)
            return 0 ;;
        *)
            return 1 ;;
    esac
}

confirm() {
    local prompt="$1"
    local default="${2:-y}"
    if [[ "${AUTO_YES}" -eq 1 ]]; then
        [[ "${default}" == "y" ]]
        return
    fi
    local hint="[Y/n]"
    [[ "${default}" == "n" ]] && hint="[y/N]"
    local ans=""
    # Read from /dev/tty so interactive prompts still work with `curl ... | sudo bash`
    if [[ -t 0 ]]; then
        read -r -p "${prompt} ${hint} " ans || true
    elif [[ -r /dev/tty ]]; then
        read -r -p "${prompt} ${hint} " ans < /dev/tty || true
    else
        ans="${default}"
    fi
    ans="${ans:-$default}"
    [[ "${ans,,}" == "y" || "${ans,,}" == "yes" || "${ans,,}" == "д" || "${ans,,}" == "да" ]]
}

backup_pam_file() {
    local file="$1"
    local stamp="$2"
    local bdir="${BACKUP_ROOT}/${stamp}"
    mkdir -p "${bdir}"
    chmod 700 "${BACKUP_ROOT}" "${bdir}"
    local base
    base="$(basename "${file}")"
    if [[ ! -f "${bdir}/${base}" ]]; then
        cp -a "${file}" "${bdir}/${base}"
    fi
}

patch_pam_service() {
    local svc="$1"
    local stamp="$2"
    local target="/etc/pam.d/${svc}"
    local vendor="/usr/lib/pam.d/${svc}"

    if is_forbidden_service "${svc}"; then
        warn "Пропуск небезопасного/глобального PAM-сервиса '${svc}' (защита от SSH и двойного срабатывания)"
        return 0
    fi

    # On Arch/systemd distros, some PAM files (polkit-1, kde) live in /usr/lib/pam.d until overridden
    if [[ ! -f "${target}" ]]; then
        if [[ -f "${vendor}" ]]; then
            info "Копирование системного шаблона ${vendor} -> ${target}"
            cp -a "${vendor}" "${target}"
            echo "${svc}" >> "${CONFIG_DIR}/created-overrides.list"
        else
            return 0
        fi
    fi

    if grep -qF "${MARKER_BEGIN}" "${target}"; then
        ok "PAM '${svc}' уже интегрирован — пропуск"
        return 0
    fi

    backup_pam_file "${target}" "${stamp}"

    local tmp
    tmp="$(mktemp)"
    chmod 644 "${tmp}"

    # Insert block safely:
    # - for su / su-l: right after pam_rootok.so so root->user doesn't trigger camera
    # - for others: right after #%PAM-1.0 header (or at line 1)
    awk -v svc="${svc}" \
        -v b="${MARKER_BEGIN}" \
        -v line="${PAM_LINE}" \
        -v e="${MARKER_END}" '
    BEGIN { inserted = 0 }
    {
        if (!inserted && (svc == "su" || svc == "su-l") && $0 ~ /pam_rootok\.so/) {
            print $0
            print b
            print line
            print e
            inserted = 1
            next
        }
        if (!inserted && svc != "su" && svc != "su-l" && NR == 1 && $0 ~ /^#%PAM-1\.0/) {
            print $0
            print b
            print line
            print e
            inserted = 1
            next
        }
        print $0
    }' "${target}" > "${tmp}"

    if ! grep -qF "${MARKER_BEGIN}" "${tmp}"; then
        {
            printf '%s\n%s\n%s\n' "${MARKER_BEGIN}" "${PAM_LINE}" "${MARKER_END}"
            cat "${target}"
        } > "${tmp}"
    fi

    mv "${tmp}" "${target}"
    chmod 644 "${target}"
    chown root:root "${target}"
    ok "Интегрировано в /etc/pam.d/${svc}"
}

handle_howdy_conflicts() {
    local stamp="$1"
    local found=()
    local f
    for f in /etc/pam.d/*; do
        [[ -f "${f}" ]] || continue
        [[ "${f}" == *.bak ]] && continue
        if grep -qE '^[[:space:]]*auth[[:space:]].*howdy' "${f}"; then
            found+=("${f}")
        fi
    done

    if [[ ${#found[@]} -eq 0 ]]; then
        return 0
    fi

    warn "Обнаружен активный Howdy в PAM-файлах:"
    for f in "${found[@]}"; do
        printf "    - %s\n" "${f}"
    done
    warn "Одновременная работа Howdy и faceid-pam вызовет конфликт за камеру и двойную проверку."

    local should_disable=0
    if [[ "${DISABLE_HOWDY}" == "yes" ]]; then
        should_disable=1
    elif [[ "${DISABLE_HOWDY}" == "no" ]]; then
        should_disable=0
    else
        if confirm "Закомментировать строки Howdy в этих файлах (бэкапы будут сохранены)?" "y"; then
            should_disable=1
        fi
    fi

    if [[ "${should_disable}" -eq 1 ]]; then
        for f in "${found[@]}"; do
            backup_pam_file "${f}" "${stamp}"
            sed -i -E 's|^([[:space:]]*auth[[:space:]].*howdy.*)$|# [disabled-by-faceid-pam] \1|' "${f}"
            ok "Howdy отключён в ${f}"
        done
    fi
}

remove_pam_integrations() {
    local f
    for f in /etc/pam.d/*; do
        [[ -f "${f}" ]] || continue
        if grep -qF "${MARKER_BEGIN}" "${f}"; then
            sed -i "/^${MARKER_BEGIN}$/,/^${MARKER_END}$/d" "${f}"
            ok "Удалено правило faceid-pam из ${f}"
        fi
        if grep -qF "# [disabled-by-faceid-pam] " "${f}"; then
            if confirm "Восстановить закомментированный Howdy в ${f}?" "n"; then
                sed -i 's|^# \[disabled-by-faceid-pam\] ||' "${f}"
                ok "Восстановлен Howdy в ${f}"
            fi
        fi
    done

    # Clean up vendor overrides we created if they are now identical to /usr/lib/pam.d/*
    if [[ -f "${CONFIG_DIR}/created-overrides.list" ]]; then
        while IFS= read -r svc; do
            [[ -n "${svc}" ]] || continue
            if [[ -f "/etc/pam.d/${svc}" && -f "/usr/lib/pam.d/${svc}" ]]; then
                if cmp -s "/etc/pam.d/${svc}" "/usr/lib/pam.d/${svc}"; then
                    rm -f "/etc/pam.d/${svc}"
                    ok "Удалён лишний override /etc/pam.d/${svc} (совпадает с /usr/lib/pam.d/${svc})"
                fi
            fi
        done < "${CONFIG_DIR}/created-overrides.list"
    fi
}

do_status() {
    echo "=== FaceID-PAM Status ==="
    if [[ -d "${INSTALL_DIR}" ]]; then
        ok "Установлен в: ${INSTALL_DIR}"
    else
        warn "Не установлен (${INSTALL_DIR} отсутствует)"
    fi
    if [[ -f "${CONFIG_FILE}" ]]; then
        echo "--- Конфиг (${CONFIG_FILE}) ---"
        grep -vE '^[[:space:]]*(#|$)' "${CONFIG_FILE}" || true
    fi
    echo "--- PAM-сервисы с faceid-pam ---"
    grep -lF "${MARKER_BEGIN}" /etc/pam.d/* 2>/dev/null || echo "  (нет)"
    if [[ -x "${CLI_BIN}" ]]; then
        echo "--- Зарегистрированные пользователи ---"
        "${CLI_BIN}" list || true
    fi
}

do_uninstall() {
    require_root
    info "Удаление FaceID-PAM..."
    remove_pam_integrations
    rm -f "${CLI_BIN}"
    rm -rf "${INSTALL_DIR}"

    if [[ -d "${CONFIG_DIR}" ]]; then
        if confirm "Удалить также конфиг, эмбеддинги лиц и бэкапы в ${CONFIG_DIR}?" "y"; then
            rm -rf "${CONFIG_DIR}"
            ok "Удалена директория ${CONFIG_DIR}"
        else
            warn "Сохранена директория ${CONFIG_DIR}"
        fi
    fi
    ok "FaceID-PAM полностью удалён."
}

setup_python_env() {
    info "Настройка изолированного Python-окружения в ${INSTALL_DIR}/venv..."
    local ort_pkg="onnxruntime"
    [[ "${USE_GPU}" -eq 1 ]] && ort_pkg="onnxruntime-gpu"

    if command -v uv >/dev/null 2>&1; then
        # Store managed Python inside INSTALL_DIR so non-root PAM callers (e.g. hyprlock) can execute it
        export UV_PYTHON_INSTALL_DIR="${INSTALL_DIR}/python"
        mkdir -p "${UV_PYTHON_INSTALL_DIR}"
        info "Найден uv — создаём venv на Python ${PYTHON_VER} (совместимо с insightface и onnxruntime)..."
        uv venv --allow-existing --python "${PYTHON_VER}" "${INSTALL_DIR}/venv"
        uv pip install --python "${INSTALL_DIR}/venv/bin/python" \
            "numpy<2.3" \
            "opencv-python-headless" \
            "${ort_pkg}" \
            "insightface" \
            "cython"
        chmod -R a+rX "${UV_PYTHON_INSTALL_DIR}"
    else
        warn "uv не найден, используем системный python3 -m venv (на Python 3.14+ сборка insightface может потребовать Python 3.12)"
        python3 -m venv "${INSTALL_DIR}/venv"
        "${INSTALL_DIR}/venv/bin/pip" install --upgrade pip wheel setuptools
        "${INSTALL_DIR}/venv/bin/pip" install \
            "numpy<2.3" \
            "opencv-python-headless" \
            "${ort_pkg}" \
            "insightface"
    fi
    ok "Python-зависимости установлены (${ort_pkg})"
}

resolve_source_files() {
    local src_py=""
    local src_sh=""

    if [[ -n "${SCRIPT_DIR}" && -f "${SCRIPT_DIR}/pam_faceid.py" ]]; then
        src_py="${SCRIPT_DIR}/pam_faceid.py"
        src_sh="${SCRIPT_PATH}"
    else
        TMP_WORK_DIR="$(mktemp -d)"
        info "Удалённая установка из ${REPO_RAW_URL}..."
        src_py="${TMP_WORK_DIR}/pam_faceid.py"
        src_sh="${TMP_WORK_DIR}/install.sh"
        download_file "${REPO_RAW_URL}/pam_faceid.py" "${src_py}"
        download_file "${REPO_RAW_URL}/install.sh" "${src_sh}"
    fi

    if [[ ! -s "${src_py}" || ! -s "${src_sh}" ]]; then
        err "Не удалось получить pam_faceid.py / install.sh (проверьте FACEID_REPO_URL=${REPO_RAW_URL})."
        exit 1
    fi

    RESOLVED_PY="${src_py}"
    RESOLVED_SH="${src_sh}"
}

write_wrappers_and_config() {
    info "Установка файлов в ${INSTALL_DIR} и ${CONFIG_DIR}..."
    mkdir -p "${INSTALL_DIR}/models" "${EMBEDDINGS_DIR}"

    resolve_source_files
    install -m 755 -o root -g root "${RESOLVED_PY}" "${INSTALL_DIR}/pam_faceid.py"
    install -m 755 -o root -g root "${RESOLVED_SH}" "${INSTALL_DIR}/install.sh"

    cat > "${PAM_WRAPPER}" <<EOF
#!/usr/bin/env bash
exec "${INSTALL_DIR}/venv/bin/python" "${INSTALL_DIR}/pam_faceid.py" auth
EOF
    chmod 755 "${PAM_WRAPPER}"
    chown root:root "${PAM_WRAPPER}"

    cat > "${CLI_BIN}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
case "\${1:-}" in
    uninstall)
        exec "${INSTALL_DIR}/install.sh" --uninstall "\${@:2}"
        ;;
    status)
        exec "${INSTALL_DIR}/install.sh" --status
        ;;
    *)
        exec "${INSTALL_DIR}/venv/bin/python" "${INSTALL_DIR}/pam_faceid.py" "\$@"
        ;;
esac
EOF
    chmod 755 "${CLI_BIN}"
    chown root:root "${CLI_BIN}"

    local provider="cpu"
    [[ "${USE_GPU}" -eq 1 ]] && provider="cuda"

    if [[ ! -f "${CONFIG_FILE}" ]]; then
        cat > "${CONFIG_FILE}" <<EOF
# Конфигурация FaceID-PAM (InsightFace buffalo_l)
MODEL_DIR=${INSTALL_DIR}/models
EMBEDDINGS_DIR=${EMBEDDINGS_DIR}
MODEL_NAME=buffalo_l
CAMERA=${CAMERA}
THRESHOLD=${THRESHOLD}
TIMEOUT=${TIMEOUT}
HOLD_SECONDS=${HOLD_SECONDS}
MIN_HITS=3
DET_SIZE=320
PROVIDER=${provider}
ABORT_IF_LID_CLOSED=1
SKIP_SERVICES=sshd,system-remote-login,remote
EOF
        chmod 644 "${CONFIG_FILE}"
        chown root:root "${CONFIG_FILE}"
        ok "Создан конфиг ${CONFIG_FILE}"
    else
        ok "Существующий конфиг ${CONFIG_FILE} сохранён"
    fi

    chown -R root:root "${INSTALL_DIR}" "${CONFIG_DIR}"
    chmod 755 "${INSTALL_DIR}" "${INSTALL_DIR}/models" "${CONFIG_DIR}" "${EMBEDDINGS_DIR}"
}

do_install() {
    require_root
    local stamp
    stamp="$(date +%Y%m%d-%H%M%S)"

    echo -e "${BOLD}=== Установка FaceID-PAM (InsightFace buffalo_l) ===${NC}"

    write_wrappers_and_config
    setup_python_env

    info "Предзагрузка модели buffalo_l в ${INSTALL_DIR}/models (для оффлайн-работы в SDDM)..."
    "${INSTALL_DIR}/venv/bin/python" "${INSTALL_DIR}/pam_faceid.py" download-model
    chmod -R a+rX "${INSTALL_DIR}/models"

    info "Проверка доступных камер..."
    "${INSTALL_DIR}/venv/bin/python" "${INSTALL_DIR}/pam_faceid.py" cameras || warn "Камера не ответила сейчас — проверьте CAMERA в ${CONFIG_FILE}"

    handle_howdy_conflicts "${stamp}"

    local services=()
    if [[ -n "${CUSTOM_SERVICES}" ]]; then
        read -r -a services <<< "${CUSTOM_SERVICES}"
    else
        local s
        for s in "${DEFAULT_SERVICES[@]}"; do
            if [[ -f "/etc/pam.d/${s}" || -f "/usr/lib/pam.d/${s}" ]]; then
                services+=("${s}")
            fi
        done
    fi

    echo ""
    info "Найденные PAM-сервисы для интеграции: ${services[*]}"
    if confirm "Интегрировать faceid-pam в эти сервисы?" "y"; then
        for s in "${services[@]}"; do
            patch_pam_service "${s}" "${stamp}"
        done
    else
        warn "Интеграция в PAM пропущена."
    fi

    echo ""
    local target_user="${SUDO_USER:-}"
    if [[ "${SKIP_ENROLL}" -eq 0 && -n "${target_user}" && "${target_user}" != "root" ]]; then
        if confirm "Записать эталонное лицо для пользователя '${target_user}' прямо сейчас?" "y"; then
            "${CLI_BIN}" enroll "${target_user}" || warn "Не удалось записать лицо. Запустите позже: sudo faceid-pam enroll ${target_user}"
            if confirm "Запустить тестовое распознавание для '${target_user}'?" "y"; then
                "${CLI_BIN}" test "${target_user}" || true
            fi
        fi
    fi

    echo ""
    ok "Готово! Полезные команды:"
    echo "  sudo faceid-pam enroll <user>              # записать лицо с камеры"
    echo "  sudo faceid-pam enroll <user> --append     # добавить фото (другое освещение/очки)"
    echo "  sudo faceid-pam import-photos <user> <dir> # импорт из папки с фото"
    echo "  sudo faceid-pam test <user>                # проверить распознавание"
    echo "  sudo faceid-pam cameras                    # список камер"
    echo "  sudo faceid-pam status                     # статус PAM"
    echo "  sudo faceid-pam uninstall                  # полный откат и удаление"
    echo "  journalctl -t faceid-pam -n 20             # логи аутентификации"
    echo ""
    warn "ВАЖНО: перед закрытием терминала проверьте sudo в новом окне: sudo -k && sudo true"
    warn "Если камера не распознает лицо за ${TIMEOUT}с, PAM автоматически перейдёт на ввод пароля."
}

case "${ACTION}" in
    install)   do_install ;;
    uninstall) do_uninstall ;;
    status)    do_status ;;
esac
