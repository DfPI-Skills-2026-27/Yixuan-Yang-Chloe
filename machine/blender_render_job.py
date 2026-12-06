"""
Background render job. Run by the server like this:

  Blender -b --factory-startup -P machine/blender_render_job.py -- recipe.json out_dir

It rebuilds the same object (the recipe is deterministic), then renders the
atmospheric hero image, the front / side / top views and exports object.glb.
"""
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_builder as bb  # noqa: E402


def main(recipe_path, out_dir):
    with open(recipe_path, encoding="utf-8") as f:
        recipe = json.load(f)
    scene = bpy.context.scene
    for ob in list(scene.objects):          # remove the factory cube / light / camera
        bpy.data.objects.remove(ob, do_unlink=True)
    scene.name = "Sound Object Machine"
    bb.build(recipe, scene_name=scene.name, live=False)
    res = bb.render_all(scene.name, out_dir, samples=int(recipe.get("samples", 48)))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "object.blend"))
    with open(os.path.join(out_dir, "render.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("RENDER_JOB_DONE", json.dumps(res))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(argv[0], argv[1])
