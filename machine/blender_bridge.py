"""
Connection to Blender.

1. LIVE (through MCP): the web server starts the same Blender MCP server that
   Codex uses (it reads ~/.codex/config.toml), and calls its tool
   `execute_blender_code` with the builder code + the recipe. The object
   appears in your open Blender, in a scene called "Sound Object Machine".
2. RENDER (background Blender): a second, invisible Blender rebuilds the same
   object and renders the hero image, the three views and the GLB file, so your
   open Blender is never frozen by rendering.
"""
import asyncio
import glob
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _resolve(cmd):
    if os.path.isabs(cmd) and os.path.exists(cmd):
        return cmd
    found = shutil.which(cmd)
    if found:
        return found
    for d in ("~/.local/bin", "~/.cargo/bin", "/opt/homebrew/bin", "/usr/local/bin"):
        p = os.path.expanduser(os.path.join(d, cmd))
        if os.path.exists(p):
            return p
    return cmd


def find_mcp_server(codex_config):
    """Reads the Blender MCP entry that you registered with `codex mcp add blender ...`."""
    p = Path(codex_config)
    if not p.exists():
        return None
    cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    for name, s in (cfg.get("mcp_servers") or {}).items():
        if "blender" in name.lower() and s.get("command"):
            return {"name": name, "command": _resolve(s["command"]),
                    "args": list(s.get("args", [])), "env": dict(s.get("env", {}))}
    return None


async def _call_code(server, code, timeout):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    env = dict(os.environ)
    env["PATH"] = env.get("PATH", "") + ":" + ":".join(
        os.path.expanduser(d) for d in ("~/.local/bin", "/opt/homebrew/bin", "/usr/local/bin"))
    env.update(server.get("env", {}))
    params = StdioServerParameters(command=server["command"], args=server["args"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), 60)
            tools = (await session.list_tools()).tools
            names = [t.name for t in tools]
            tool = next((t for t in tools if t.name == "execute_blender_code"), None) or \
                next((t for t in tools if ("exec" in t.name or "python" in t.name) and "cli" not in t.name), None)
            if tool is None:
                raise RuntimeError("No code tool found. Tools: " + ", ".join(names))
            schema = tool.inputSchema or {}
            props = schema.get("properties", {})
            key = next((k for k in schema.get("required", [])
                        if props.get(k, {}).get("type") == "string"), None)
            key = key or ("code" if "code" in props else next(iter(props), "code"))
            res = await asyncio.wait_for(session.call_tool(tool.name, {key: code}), timeout)
            text = "\n".join(getattr(c, "text", "") or "" for c in res.content)
            if getattr(res, "isError", False):
                raise RuntimeError(text[-1500:])
            return tool.name, text


def _run(coro):
    """Run an async MCP call from a script, the web server or a Jupyter notebook."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures   # Jupyter already runs an event loop: use a thread
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_code(code, codex_config, timeout=60):
    """Send any Python code to the open Blender through MCP. Returns (tool name, reply)."""
    server = find_mcp_server(codex_config)
    if server is None:
        raise RuntimeError(f"No Blender MCP server found in {codex_config}")
    return _run(_call_code(server, code, timeout))


def live_build_code(recipe):
    """Python sent to Blender. Blender runs on this computer, so it reads the builder and the recipe
    from disk: the message through MCP stays tiny (a long message can time the bridge out)."""
    import tempfile
    rp = Path(tempfile.gettempdir()) / "som_live_recipe.json"
    rp.write_text(json.dumps(recipe), encoding="utf-8")
    return (
        "import types, json\n"
        f"_src = open({str(HERE / 'blender_builder.py')!r}, encoding='utf-8').read()\n"
        "_mod = types.ModuleType('som_builder')\n"
        "exec(compile(_src, 'som_builder', 'exec'), _mod.__dict__)\n"
        f"_recipe = json.load(open({str(rp)!r}, encoding='utf-8'))\n"
        "_info = _mod.build(_recipe, live=True)\n"
        "print('SOM_BUILD_OK', json.dumps(_info))\n"
    )


def build_live(recipe, codex_config, timeout=240):
    server = find_mcp_server(codex_config)
    if server is None:
        raise RuntimeError(f"No Blender MCP server found in {codex_config}. "
                           "Register it with: codex mcp add blender -- <command>")
    tool, text = _run(_call_code(server, live_build_code(recipe), timeout))
    if "SOM_BUILD_OK" not in (text or ""):          # Blender answered, but the build itself failed
        raise RuntimeError("the build inside Blender failed: " + (text or "no reply")[-500:])
    return {"server": server["name"], "tool": tool, "reply": text[-600:]}


def load_into_blender(blend_path, codex_config, timeout=90):
    """Put the rendered model into the open Blender (scene "Sound Object Machine") through MCP."""
    server = find_mcp_server(codex_config)
    if server is None:
        raise RuntimeError("No Blender MCP server found")
    code = f"""
import bpy
path = {str(blend_path)!r}
scene = bpy.data.scenes.get("Sound Object Machine") or bpy.data.scenes.new("Sound Object Machine")
if bpy.context.window is not None:
    bpy.context.window.scene = scene
for name in ("SoundObject", "Atmosphere"):
    c = bpy.data.collections.get(name)
    if c:
        for ob in list(c.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
with bpy.data.libraries.load(path, link=False) as (src, dst):
    dst.objects = [n for n in src.objects]
coll = bpy.data.collections.get("SoundObject") or bpy.data.collections.new("SoundObject")
if coll.name not in scene.collection.children:
    scene.collection.children.link(coll)
n = 0
for ob in dst.objects:
    if ob is not None and ob.type in ("MESH", "LIGHT", "CAMERA"):
        coll.objects.link(ob)
        n += 1
cam = next((o for o in dst.objects if o and o.name.startswith("hero_cam")), None)
if cam:
    scene.camera = cam
for area in bpy.context.window.screen.areas if bpy.context.window else []:
    if area.type == "VIEW_3D":
        area.spaces.active.shading.type = "MATERIAL"
print("SOM_LOAD_OK", n)
"""
    tool, text = _run(_call_code(server, code, timeout))
    return {"server": server["name"], "tool": tool, "reply": text[-300:]}


def find_blender(configured):
    if configured and os.path.exists(configured):
        return configured
    for c in sorted(glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender"), reverse=True):
        return c
    return shutil.which("blender")


def render(recipe_path, out_dir, blender_app, timeout=1200, log_path=None):
    exe = find_blender(blender_app)
    if not exe:
        raise RuntimeError("Blender not found. Set BLENDER_APP in config.py")
    cmd = [exe, "-b", "--factory-startup", "-P", str(HERE / "blender_render_job.py"),
           "--", str(recipe_path), str(out_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if log_path:
        Path(log_path).write_text(proc.stdout[-20000:] + "\n" + proc.stderr[-20000:], encoding="utf-8")
    res_file = Path(out_dir) / "render.json"
    if proc.returncode != 0 or not res_file.exists():
        tail = (proc.stderr or proc.stdout)[-1200:]
        raise RuntimeError("Background render failed:\n" + tail)
    return json.loads(res_file.read_text(encoding="utf-8"))
