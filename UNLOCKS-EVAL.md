# NVIDIA juice options for RTX 2050 (GA107, this laptop) — evaluated 2026-12-24

Measured starting point on this machine: driver 620.85, CUDA 13.5, kernel
7.3.8-cachyos, Secure Boot **disabled**, limine boot, power cap hard-locked
55 W (`nvidia-smi` Max = Current), `/etc/modprobe.d/nvidia.conf` sets
`NVreg_DynamicPowerManagement=0x02` (fine-grained RTD3).

## 1. gpu-unlock (Zagitta) — tensor-rate unlock

What: pre-driver kernel module runs a signed SEC2 booter ROP chain, opens FEAT
aperture, writes SS0=`0x88888888` / SS1=`0x8`, FLRs the GPU before stock driver
binds. Removes GeForce half-rate cap on FP16/BF16/TF32 tensor math with FP32
accumulate. No VBIOS flash, no patched driver, bit-identical outputs.

Upstream support: Ampere list starts at RTX 3050 (+ 3070/3080 laptops);
**no GA107 / no 0x25ad in the device table — upstream refuses this card.**
Port exists and is verified on the exact chip:
`Nixon-H/gpu-unlock-rtx2050` (10de:25ad) — ASUS TigerLake laptop, Debian 13,
kernel 7.2.11, driver 615.71.10 open modules: BF16 GEMM 24.5 TFLOPS vs ~13.8
locked ceiling; thermals 83–87 °C at 68–70 W (their board's 70 W hard max).
Also `BrightRaider/universal-gpu-unlock` (UEFI/USB-first, Windows-oriented)
and Zagitta PR #357 (GA107).

Expected gain HERE (honest): decode ≈ 0 (memory-bandwidth bound, Zagitta's
own table: GGUF decode unchanged, llama.cpp 0–15% long-context); prefill with
BF16 tensor kernels +25–55%. Our 55 W cap (vs their 70 W) trims the peak.
So value arrives only once our CUDA prefill uses HMMA BF16/FP16-acc32.

Stability on this laptop:
- Laptop caveat is real: RTD3 idle power-off resets the unlock (upstream
  3.0-beta note; suspend recovery does not cover idle power-off). Our
  `DynamicPowerManagement=0x02` would silently re-lock while idle. Nixon's
  port claims suspend/resume re-unlock; idle RTD3 is the unresolved path.
  Fix options: `0x00` (GPU never sleeps — battery/heat cost) or accept
  re-lock after idle and re-unlock on next boot/resume only.
- Install path mismatch: Nixon's installer is Debian/initramfs-tools/GRUB.
  This box is CachyOS + mkinitcpio + limine: use Zagitta's Arch target and
  add the GA107 device patch, limine cmdline entry instead of grub config.
- Failure mode: if the booter chain faults, screen blanks at boot; recovery
  is booting another entry without `gpu_unlock.targets=` (keep entries).
  Secure Boot is off, so DKMS signing is not a blocker.

Verdict: **worth it later, not now.** Revisit when CUDA prefill exists to
measure against. Keep as isolated, reversible experiment (boot-entry opt-in).

## 2. nvdriver (clean-room Rust kernel driver)

What: drop-in replacement kernel driver, stock userspace unmodified.
Ampere (GA102–GA107) status per their matrix: **community-reported only**
(RTX A4500, RTX 3090/3080 Ti, 3050M field reports); GA107 mobile is not
maintainer-verified on silicon. Their own warning: failed bring-up can hang
the machine until power cycle; test in a disposable VFIO VM first.

Performance truth from their PERFORMANCE.md: default ≈ parity (V100 token
gen 96.5% of stock, pp512 +5.9% default). The headline +26% numbers are
**overclocks** (V100 HBM2 877→1107 MHz, RTX 4060 +200/+2000 clocks) enabled
by removing locks, plus a faster cold CUDA init. Auto-tune (`nvdriver-tune`)
probes clocks live and "a marginal card can panic or reset" — their words.

Interesting-for-us features: unprivileged profiling by default, laptop TGP
override (opt-in, AC-only, VBIOS-clamped) — our stock cap is hard 55 W.
Risks here: daily-driver laptop, hybrid i915 display path, kernel 7.3.8 +
driver 620 combo newer than their 580/620.70 test base.

Verdict: **do not install on bare metal.** VM experiment only, someday,
if a specific unlock (TGP raise / GDDR6 clock) is worth chasing. The
profiling unlock (below) is available on stock driver without this risk.

## 3. Stock-driver tuning available right now (safe, small)

- `NVreg_RestrictProfilingToAdminUsers=0` in modprobe: enables nsys/ncu
  without root when we start CUDA kernel profiling. Safe, do then.
- Persistence mode + locked clocks (`nvidia-smi -lgc`/`-lmc`): test when
  benchmarking; Nixon's 2050 measurements show clock-lock ≈ +1%, full fans
  ≈ +2% — power cap dominates, expect ≤ low single digits.
- Power limit cannot be raised on stock (Max = 55 W here).

## Bottom line

None of these change decode speed on this card (bandwidth-bound). The
tensor unlock is real juice for prefill/training-class work and is
reversible; nvdriver is a research project with hang risk on a daily
driver. Sequence: build engine → CUDA prefill → measure BF16 path →
then trial gpu-unlock-2050 port via a Limine boot entry.
