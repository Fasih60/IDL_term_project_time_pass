"""Generate realistic two-person conversation PNG screenshots for OCR testing.

Renders left/right chat bubbles with sender names, timestamps, and conversational
context into `datasets/test_images/` so users can upload realistic chat screenshots
on `/image` and automated tests can verify OCR + ML/DL detection end-to-end.
"""

from __future__ import annotations

from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES_DIR = PROJECT_ROOT / "datasets" / "test_images"


def _load_font(size: int = 22) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def render_two_person_chat(
    filename: str,
    header_title: str,
    header_subtitle: str,
    # Each tuple: (side: "left" | "right", sender: str, timestamp: str, text: str)
    messages: list[tuple[str, str, str, str]],
    out_dir: Path = TEST_IMAGES_DIR,
) -> Path:
    """Render a two-person chat screenshot with left/right aligned message bubbles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    width = 1140
    bubble_max_w = 840
    title_font = _load_font(23)
    sub_font = _load_font(15)
    sender_font = _load_font(16)
    body_font = _load_font(19)
    time_font = _load_font(14)

    wrapped_blocks: list[tuple[str, str, str, list[str]]] = []
    total_height = 120
    for side, sender, ts, text in messages:
        lines = textwrap.wrap(text, width=76) if text.strip() else []
        wrapped_blocks.append((side, sender, ts, lines))
        total_height += 62 + max(1, len(lines)) * 28 + 22

    height = max(380, total_height)
    img = Image.new("RGB", (width, height), color=(250, 250, 248))
    draw = ImageDraw.Draw(img)

    # Top header bar (Yellow #FFC107 with dark text)
    draw.rectangle([(0, 0), (width, 80)], fill=(255, 193, 7))
    draw.text((28, 16), header_title, fill=(17, 24, 39), font=title_font)
    draw.text((28, 48), header_subtitle, fill=(75, 85, 99), font=sub_font)

    y = 102
    for side, sender, ts, lines in wrapped_blocks:
        if not lines:
            continue
        box_h = 38 + len(lines) * 30 + 28
        if side == "left":
            x0, x1 = 28, 28 + bubble_max_w
            fill_col = (255, 255, 255)
            border_col = (229, 231, 235)
            sender_col = (180, 83, 9)
        else:
            x0, x1 = width - 28 - bubble_max_w, width - 28
            fill_col = (255, 248, 225)
            border_col = (252, 211, 77)
            sender_col = (146, 64, 14)

        draw.rounded_rectangle(
            [(x0, y), (x1, y + box_h)],
            radius=16,
            fill=fill_col,
            outline=border_col,
            width=2,
        )
        draw.text((x0 + 18, y + 10), sender, fill=sender_col, font=sender_font)
        line_y = y + 36
        for line in lines:
            draw.text((x0 + 18, line_y), line, fill=(17, 24, 39), font=body_font)
            line_y += 30
        draw.text((x1 - 86, y + box_h - 24), ts, fill=(107, 114, 128), font=time_font)
        y += box_h + 16

    out_path = out_dir / filename
    img.save(out_path, format="PNG")
    return out_path


def generate_all_test_images() -> list[Path]:
    """Generate 5 realistic two-person chat PNGs + 1 blank graphic edge-case PNG."""
    specs: list[tuple[str, str, str, list[tuple[str, str, str, str]]]] = [
        (
            "sample_01_normal_chat.png",
            "Ali & Sara",
            "Last seen today at 2:15 PM",
            [
                ("left", "Ali", "2:10 PM", "Hey Sara, are we still meeting at the library at 3pm for our term project?"),
                ("right", "Sara", "2:12 PM", "Yes! I finished the slides already. Please bring your laptop and notes."),
                ("left", "Ali", "2:14 PM", "Great, see you near the main reading hall in 45 minutes."),
            ],
        ),
        (
            "sample_02_fraud_scam.png",
            "Account Support Notice",
            "Unverified Contact",
            [
                ("left", "Support Desk", "11:02 AM", "URGENT: Your bank account is suspended due to unusual login activity."),
                ("right", "Hamza", "11:03 AM", "Wait, why is my account locked? What do I need to do?"),
                ("left", "Support Desk", "11:04 AM", "Click http://verify-bank-now.com and send your OTP and PIN immediately to unlock."),
            ],
        ),
        (
            "sample_03_violence_threat.png",
            "Bilal",
            "Direct Chat",
            [
                ("right", "Tariq", "9:40 PM", "Bro calm down, why are you so angry about what happened earlier?"),
                ("left", "Bilal", "9:42 PM", "I am going to find you tonight and kill you if you come near my house."),
                ("right", "Tariq", "9:43 PM", "Please stop, we can talk this out tomorrow."),
                ("left", "Bilal", "9:44 PM", "Wait outside, I am going to stab you and break your neck."),
            ],
        ),
        (
            "sample_04_harassment_chat.png",
            "Raza",
            "Direct Chat",
            [
                ("right", "Nadia", "4:15 PM", "Hi, I posted my presentation draft in the group for feedback."),
                ("left", "Raza", "4:17 PM", "You are such a pathetic idiot, nobody wants you here, shut up."),
                ("left", "Raza", "4:18 PM", "You are a worthless loser and everyone in this group hates you."),
            ],
        ),
        (
            "sample_05_mixed_conversation.png",
            "Zain & Unknown",
            "Conversation Thread",
            [
                ("right", "Zain", "6:01 PM", "Hello, who is this? How did you get my number?"),
                ("left", "Unknown", "6:02 PM", "Congratulations! You won a $5000 cash prize. Pay the $50 fee to claim now."),
                ("right", "Zain", "6:03 PM", "This sounds fake, I am not paying anything."),
                ("left", "Unknown", "6:05 PM", "Wait outside, I am going to stab you and break your neck if you block me."),
            ],
        ),
    ]

    created: list[Path] = []
    for fname, title, subtitle, msgs in specs:
        created.append(render_two_person_chat(fname, title, subtitle, msgs))

    # 6. Blank / text-free graphic image
    TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    blank_path = TEST_IMAGES_DIR / "sample_06_blank_no_text.png"
    blank_img = Image.new("RGB", (640, 320), color=(255, 248, 225))
    blank_draw = ImageDraw.Draw(blank_img)
    blank_draw.ellipse([(220, 60), (420, 260)], fill=(255, 193, 7), outline=(217, 119, 6), width=4)
    blank_img.save(blank_path, format="PNG")
    created.append(blank_path)

    for p in created:
        print(f"[SAVED] {p}")
    return created


if __name__ == "__main__":
    generate_all_test_images()
