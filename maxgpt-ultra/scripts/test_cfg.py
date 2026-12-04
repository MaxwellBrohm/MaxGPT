"""Tests the allocator choice in cfg.py. Run from maxgpt-ultra/:  python scripts/test_cfg.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cfg import cuda_alloc_conf, on_intel_gpus   # noqa: E402

KEY = "PYTORCH_CUDA_ALLOC_CONF"


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


print("[1] NVIDIA cards with a current driver, or one that cannot be read, get expandable segments")
for major in (0, 525, 580):
    env = {}
    cuda_alloc_conf(env, driver_major=major)
    if env.get(KEY) != "expandable_segments:True":
        fail(f"driver {major}: {env}")

print("[2] an old driver keeps the default allocator")
for major in (470, 524):
    env = {}
    cuda_alloc_conf(env, driver_major=major)
    if KEY in env:
        fail(f"driver {major}: {env}")

print("[3] a setting that is already there is never replaced")
env = {KEY: "max_split_size_mb:128"}
cuda_alloc_conf(env, driver_major=580)
if env[KEY] != "max_split_size_mb:128":
    fail(f"explicit setting: {env}")

print("[4] Intel GPUs are left alone, however they are named to the process")
for name, value in (("ZE_AFFINITY_MASK", "0,1,2,3"), ("ZE_AFFINITY_MASK", "0"), ("ONEAPI_DEVICE_SELECTOR", "level_zero:0")):
    for major in (0, 580):
        env = {name: value}
        cuda_alloc_conf(env, driver_major=major)
        if KEY in env:
            fail(f"{name}={value}, driver {major}: the allocator setting breaks multi-card training on Intel GPUs: {env}")
    if not on_intel_gpus({name: value}):
        fail(f"{name}={value} should count as Intel GPUs")
for env in ({}, {"ZE_AFFINITY_MASK": ""}, {"CUDA_VISIBLE_DEVICES": "0"}):
    if on_intel_gpus(env):
        fail(f"{env} should not count as Intel GPUs")

print("[5] with no arguments it works on the real environment and never raises")
saved = {k: os.environ.pop(k) for k in (KEY, "ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR") if k in os.environ}
try:
    os.environ["ZE_AFFINITY_MASK"] = "0"
    cuda_alloc_conf()
    if KEY in os.environ:
        fail("the real environment was changed although Intel GPUs are named")
finally:
    for k in (KEY, "ZE_AFFINITY_MASK"):
        os.environ.pop(k, None)
    os.environ.update(saved)

print("ALL CHECKS PASSED")
