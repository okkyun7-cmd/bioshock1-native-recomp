#!/usr/bin/env python3
"""Prepare and apply rexglue-v0.0.7-audio-deadlock-fix.patch + Korean 54540822 XAudio2 event addresses."""
import pathlib
import subprocess
import sys

sdk_dir = pathlib.Path(sys.argv[1])
patch_src = pathlib.Path("patches/rexglue-v0.0.7-audio-deadlock-fix.patch")

raw = patch_src.read_bytes()
if raw.startswith(b"\xef\xbb\xbf"):
    raw = raw[3:]
text = raw.replace(b"\r\n", b"\n").decode("utf-8", errors="replace")

# Filter out submodule dirty-commit diffs (thirdparty/*) except thirdparty/CMakeLists.txt
parts = text.split("diff --git ")
kept = [parts[0]]
for p in parts[1:]:
    hdr = p.splitlines()[0]
    if "Subproject commit" in p or (hdr.startswith("a/thirdparty/") and not hdr.startswith("a/thirdparty/CMakeLists.txt")):
        continue
    kept.append("diff --git " + p)

clean_patch = pathlib.Path("/tmp/audio_fix.patch")
clean_patch.write_text("".join(kept), encoding="utf-8", newline="\n")

res = subprocess.run(
    ["git", "-C", str(sdk_dir), "apply", "--reject", "--whitespace=nowarn", str(clean_patch)],
    capture_output=True,
    text=True,
)
print("git apply rc:", res.returncode)
if res.stdout:
    print(res.stdout)
if res.stderr:
    print(res.stderr)

# Ensure kAndroid exists in native_window.h
nw = sdk_dir / "include/rex/platform/native_window.h"
nw_txt = nw.read_text(encoding="utf-8")
if "kAndroid" not in nw_txt:
    nw_txt = nw_txt.replace("kX11,", "kX11,\n    kAndroid,", 1)
    nw.write_text(nw_txt, encoding="utf-8", newline="\n")
    print("Added kAndroid to native_window.h")

# Provide stub include/rex/main_android.h (not tracked in upstream git diff)
main_android_h = sdk_dir / "include/rex/main_android.h"
if not main_android_h.exists():
    main_android_h.write_text("#pragma once\n#include <rex/platform.h>\n", encoding="utf-8", newline="\n")
    print("Created stub include/rex/main_android.h")

# Provide link-stub src/base/fiber_android.cpp (librexbase.so is NOT shipped; APK keeps its original librexbase.so)
fiber_cpp = sdk_dir / "src/base/fiber_android.cpp"
if not fiber_cpp.exists():
    fiber_inc = None
    for f in (sdk_dir / "include").rglob("*.h"):
        if "ConvertCurrentThread" in f.read_text(encoding="utf-8", errors="ignore"):
            rel = f.relative_to(sdk_dir / "include").as_posix()
            fiber_inc = f"#include <{rel}>"
            break
    assert fiber_inc, "Could not find header declaring Fiber::ConvertCurrentThread!"
    fiber_cpp.write_text(
        f"""{fiber_inc}
namespace rex::platform {{
Fiber* Fiber::ConvertCurrentThread() {{ return nullptr; }}
Fiber* Fiber::Create(size_t, void (*)(void*), void*) {{ return nullptr; }}
void Fiber::Destroy() {{}}
void Fiber::SwitchTo(Fiber*) {{}}
Fiber* Fiber::GetCurrent() {{ return nullptr; }}
}}  // namespace rex::platform
""",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Created stub src/base/fiber_android.cpp using {fiber_inc}")

# Extend XAudio2 deadlock recovery in xboxkrnl_threading.cpp to handle BOTH:
#   World  (545407D8): trigger=0x82b2cd90, reply=0x82b2cd80, stop=0x82b2cd5c
#   Korea  (54540822): trigger=0x82b2cdb0, reply=0x82b2cda0, stop=0x82b2cd7c
thr = sdk_dir / "src/kernel/xboxkrnl/xboxkrnl_threading.cpp"
txt = thr.read_text(encoding="utf-8")

old1 = """  if (addr == 0x82b2cd90u) {
    auto* t = KernelThread::GetCallingThread();
    if (t && t->GetName().starts_with("Audio Worker")) {
      // Clear any stale reply signal on 0x82b2cd80 left over from the old XAudio2 mix thread
      // exiting during intro -> Main Menu teardown, before waking the new mix thread!
      if (Pinned<EventObject> reply(
              kernel::GetCurrent().GetObjectTable().GetByAddress(0x82b2cd80u));
          reply) {
        reply->Reset();
      }
    }
  }"""

new1 = """  if (addr == 0x82b2cd90u || addr == 0x82b2cdb0u) {
    auto* t = KernelThread::GetCallingThread();
    if (t && t->GetName().starts_with("Audio Worker")) {
      // Clear any stale reply signal left over from the old XAudio2 mix thread
      // (World 545407D8: 0x82b2cd80, Korea 54540822: 0x82b2cda0).
      const u32 reply_addr = (addr == 0x82b2cdb0u) ? 0x82b2cda0u : 0x82b2cd80u;
      if (Pinned<EventObject> reply(
              kernel::GetCurrent().GetObjectTable().GetByAddress(reply_addr));
          reply) {
        reply->Reset();
      }
    }
  }"""

old2 = "    const bool is_bs1_xaudio_sync = (count == 2 && obj0 == 0x82b2cd80u && obj1 == 0x82b2cd5cu);"
new2 = """    const u32 bs1_xaudio_trigger =
        (count == 2 && obj0 == 0x82b2cd80u && obj1 == 0x82b2cd5cu)   ? 0x82b2cd90u
        : (count == 2 && obj0 == 0x82b2cda0u && obj1 == 0x82b2cd7cu) ? 0x82b2cdb0u
                                                                      : 0u;
    const bool is_bs1_xaudio_sync = (bs1_xaudio_trigger != 0u);"""

old3 = """        KeSetEvent(0x82b2cd90u, 1, 0);
        if (timeouts == 1 || timeouts == 20) {
          char buf[200];
          std::snprintf(buf, sizeof(buf),
                        "APU-RECOVER: WaitMultiple timeout #%u on {0x%08x, 0x%08x}, re-signaled 0x82b2cd90",
                        timeouts, obj0, obj1);"""

new3 = """        KeSetEvent(bs1_xaudio_trigger, 1, 0);
        if (timeouts == 1 || timeouts == 20) {
          char buf[200];
          std::snprintf(buf, sizeof(buf),
                        "APU-RECOVER: WaitMultiple timeout #%u on {0x%08x, 0x%08x}, re-signaled 0x%08x",
                        timeouts, obj0, obj1, bs1_xaudio_trigger);"""

assert old1 in txt, "old1 not found in xboxkrnl_threading.cpp"
assert old2 in txt, "old2 not found in xboxkrnl_threading.cpp"
assert old3 in txt, "old3 not found in xboxkrnl_threading.cpp"
txt = txt.replace(old1, new1, 1).replace(old2, new2, 1).replace(old3, new3, 1)
thr.write_text(txt, encoding="utf-8", newline="\n")
print("Patched xboxkrnl_threading.cpp for BOTH World (545407D8) and Korea (54540822)!")
