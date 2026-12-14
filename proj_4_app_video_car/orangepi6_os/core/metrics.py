import os
import glob
import psutil


def _read_text(path: str):
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except Exception:
        return None


def get_thermals() -> dict:
    zones = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t_raw = _read_text(os.path.join(z, "temp"))
        if t_raw is None:
            continue
        try:
            temp_c = round(int(t_raw) / 1000.0, 1)
        except ValueError:
            continue
        ztype = _read_text(os.path.join(z, "type")) or os.path.basename(z)
        zones[ztype] = temp_c
    return zones


def get_npu_hw_info() -> dict:
    info = {}
    pm_status = _read_text("/sys/devices/platform/CIXH4000:00/power/runtime_status")
    pm_ctrl = _read_text("/sys/devices/platform/CIXH4000:00/power/control")
    if pm_status:
        info["power_status"] = pm_status
    if pm_ctrl:
        info["power_control"] = pm_ctrl

    for d in sorted(glob.glob("/sys/class/devfreq/*")):
        name = os.path.basename(d)
        cur = _read_text(os.path.join(d, "cur_freq"))
        if cur and cur.isdigit():
            mhz = round(int(cur) / 1_000_000.0, 0)
            info[name] = f"{int(mhz)} MHz"
    return info


def get_system_metrics() -> dict:
    mem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    per_cpu = psutil.cpu_percent(interval=None, percpu=True)
    cpu_total = round(sum(per_cpu) / len(per_cpu), 1) if per_cpu else psutil.cpu_percent(interval=None)
    freq = psutil.cpu_freq()
    try:
        load1, load5, load15 = [round(x, 2) for x in os.getloadavg()]
    except Exception:
        load1 = load5 = load15 = 0.0

    thermals = get_thermals()
    main_temp = next(iter(thermals.values()), 0.0)

    return {
        "cpu_percent": cpu_total,
        "cpu_per_core": [round(c, 0) for c in per_cpu],
        "cpu_freq_mhz": round(freq.current, 0) if freq else 0,
        "load_avg": [load1, load5, load15],
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_percent": mem.percent,
        "swap_used_gb": round(swap.used / (1024**3), 2),
        "temp_c": main_temp,
        "thermals": thermals,
        "npu_hw": get_npu_hw_info(),
    }
