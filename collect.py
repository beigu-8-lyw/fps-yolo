"""Capture Doom imps, demons, and imp fireballs for YOLO training."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw
import yaml
import vizdoom as vzd


SCENARIOS = ("basic", "defend_the_center", "defend_the_line", "take_cover")
SPLITS = ("train", "val", "test")
CLASS_IDS = {"DoomImp": 0, "Demon": 1, "DoomImpBall": 2}
CLASS_NAMES = {0: "doom_imp", 1: "demon", 2: "fireball"}
PREVIEW_COLORS = ("lime", "cyan", "orange")
RESOLUTIONS = {
    "640x480": vzd.ScreenResolution.RES_640X480,
    "800x600": vzd.ScreenResolution.RES_800X600,
    "1024x768": vzd.ScreenResolution.RES_1024X768,
}


def capture_scenario(args, scenario, scenario_index, output, counts):
    rng = random.Random(args.seed + scenario_index)
    held_out = max(1, args.episodes // 10)
    assignment = ["val", "test"] * held_out
    assignment += ["train"] * (args.episodes - len(assignment))
    if args.test_only:
        assignment = ["test"] * args.episodes
    else:
        rng.shuffle(assignment)
    preview_counts = Counter()
    observed_names = Counter()

    game = vzd.DoomGame()
    game.load_config(str(Path(vzd.scenarios_path) / f"{scenario}.cfg"))
    game.set_window_visible(False)
    game.set_screen_resolution(RESOLUTIONS[args.resolution])
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_labels_buffer_enabled(True)
    game.set_seed(args.seed + scenario_index)
    game.init()
    try:
        number_of_buttons = game.get_available_buttons_size()
        actions = [[0] * number_of_buttons]
        for index in range(number_of_buttons):
            action = [0] * number_of_buttons
            action[index] = 1
            actions.append(action)

        for episode, split in enumerate(assignment):
            game.new_episode()
            episode_stem = f"{scenario}_{episode:05d}"
            sequence = []
            for frame in range(args.frames_per_episode):
                if game.is_episode_finished():
                    break
                state = game.get_state()
                image = Image.fromarray(state.screen_buffer)
                width, height = image.size
                boxes = []
                annotations = []
                fireball_ids = {}
                for label in state.labels:
                    observed_names[label.object_name] += 1
                    class_id = CLASS_IDS.get(label.object_name)
                    if class_id is None:
                        continue
                    x1, y1 = max(0, label.x), max(0, label.y)
                    x2 = min(width, label.x + label.width)
                    y2 = min(height, label.y + label.height)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes.append((class_id, (x1, y1, x2 - 1, y2 - 1)))
                    counts[split, class_id] += 1
                    xywh = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                            (x2 - x1) / width, (y2 - y1) / height)
                    if class_id == CLASS_IDS["DoomImpBall"]:
                        fireball_ids[len(annotations)] = label.object_id
                    annotations.append(f"{class_id} " + " ".join(f"{value:.6f}" for value in xywh))

                stem = f"{episode_stem}_{frame:04d}"
                sequence.append({"frame": stem, "tic": state.tic, "fireball_ids": fireball_ids})
                image.save(output / "images" / split / f"{stem}.png", compress_level=1)
                if annotations:
                    label_path = output / "labels" / split / f"{stem}.txt"
                    label_path.write_text("\n".join(annotations) + "\n", encoding="utf-8")
                counts[split, "images"] += 1
                preview_classes = {class_id for class_id, _ in boxes
                                   if preview_counts[split, class_id] < 3}
                if preview_classes:
                    overlay = ImageDraw.Draw(image)
                    for class_id, box in boxes:
                        color = PREVIEW_COLORS[class_id]
                        overlay.rectangle(box, outline=color, width=2)
                        overlay.text((box[0], max(0, box[1] - 12)), CLASS_NAMES[class_id], fill=color)
                    image.save(output / "previews" / f"{split}_{stem}.png")
                    preview_counts.update((split, class_id) for class_id in preview_classes)

                game.make_action(rng.choice(actions), args.frame_skip)
            track_file = output / "tracks" / split / f"{episode_stem}.json"
            track_file.write_text(json.dumps(sequence), encoding="utf-8")
    finally:
        game.close()
    print(f"{scenario}: observed labels {dict(observed_names)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/doom-three-class"))
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["defend_the_line"])
    parser.add_argument("--episodes", type=int, default=60, help="Episodes per scenario")
    parser.add_argument("--frames-per-episode", type=int, default=60)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--resolution", choices=RESOLUTIONS, default="640x480")
    parser.add_argument("--test-only", action="store_true", help="Put all episodes in a separate test set")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    minimum_episodes = 1 if args.test_only else 3
    if args.episodes < minimum_episodes or args.frames_per_episode < 1 or args.frame_skip < 1:
        parser.error(f"Use at least {minimum_episodes} episodes and positive frame counts and frame skip.")
    if not 0 <= args.seed <= 2**32 - len(SCENARIOS):
        parser.error("Seed must fit in ViZDoom's unsigned range after adding scenario IDs.")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"Choose an empty output directory to avoid mixing datasets: {output}")
    splits = ("test",) if args.test_only else SPLITS
    for split in splits:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
        (output / "tracks" / split).mkdir(parents=True)
    (output / "previews").mkdir()

    counts = Counter()
    for scenario in dict.fromkeys(args.scenarios):
        capture_scenario(args, scenario, SCENARIOS.index(scenario), output, counts)
    missing = []
    for split in splits:
        totals = {name: counts[split, class_id] for class_id, name in CLASS_NAMES.items()}
        print(f"{split}: {counts[split, 'images']} images, boxes by class: {totals}")
        if counts[split, "images"] == 0:
            parser.exit(1, f"No frames collected for {split}.\n")
        if not args.test_only:
            missing.extend(f"{split}/{name}" for name, total in totals.items() if total == 0)
    if missing:
        parser.exit(1, f"Missing class labels: {', '.join(missing)}. "
                       "Include defend_the_line and collect more episodes in a new output directory.\n")

    dataset = {split: f"images/{split}" for split in splits}
    dataset["names"] = CLASS_NAMES
    (output / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    print(f"Dataset: {output / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
