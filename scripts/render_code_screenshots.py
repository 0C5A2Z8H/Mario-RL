"""Render 300-DPI academic syntax-highlighted screenshots of core RL source modules.

Reads live source files directly from the repository so line numbers and code
always match `outputs/CODE_ALGORITHM_MAP.md` verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import (
    Comment,
    Keyword,
    Literal,
    Name,
    Number,
    Operator,
    Punctuation,
    String,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report" / "figures" / "code"

MONO_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
MONO_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]
SANS_BOLD_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


@dataclass(frozen=True)
class CodeSlice:
    rel_path: str
    start_line: int  # 1-based inclusive
    end_line: int  # 1-based inclusive
    label: str


@dataclass(frozen=True)
class ScreenshotSpec:
    filename: str
    title: str
    slices: tuple[CodeSlice, ...]


SPECS: tuple[ScreenshotSpec, ...] = (
    ScreenshotSpec(
        filename="code_01_env_reward.png",
        title="环境状态转移包装器：Sticky 动作滞后与四模式奖励函数",
        slices=(
            CodeSlice(
                "src/envs/wrappers.py",
                38,
                45,
                "StickyActionWrapper.step — 实际执行动作滞后与记录",
            ),
            CodeSlice(
                "src/envs/wrappers.py",
                171,
                188,
                "MarioRewardWrapper.step（开头核心段）— Shaped / Raw / Sparse / Pure 四种外在回报",
            ),
        ),
    ),
    ScreenshotSpec(
        filename="code_02_backbones_ac.png",
        title="双视觉特征编码器：NatureCNN 步幅卷积与 IMPALA-ResNet 残差堆叠",
        slices=(
            CodeSlice(
                "src/models/cnn.py",
                60,
                73,
                "NatureCNN — 三层正交初始化步幅卷积编码器 (4×84×84 → 64×7×7 → 512)",
            ),
            CodeSlice(
                "src/models/cnn.py",
                90,
                108,
                "ImpalaResNet — 三阶段残差卷积堆叠编码器 (保留 32×11×11 空间特征网格)",
            ),
        ),
    ),
    ScreenshotSpec(
        filename="code_03_dqn_rainbow.png",
        title="离策略价值学习：Double 选评解耦、Dueling 去均值、N-Step 与 SumTree 优先回放",
        slices=(
            CodeSlice(
                "src/agents/dqn.py",
                9,
                16,
                "td_targets — 在线网络选动作、目标网络估值 (Double Q 解耦)",
            ),
            CodeSlice(
                "src/models/q_network.py",
                25,
                29,
                "DuelingQNetwork.forward — 状态价值 V(s) 与零均值优势 A(s,a) 合成",
            ),
            CodeSlice(
                "src/buffers/replay_buffer.py",
                38,
                48,
                "NStepAccumulator.add（尾部窗口段）— 多步折扣累积与终止自举掩码",
            ),
            CodeSlice(
                "src/buffers/replay_buffer.py",
                299,
                309,
                "PrioritizedReplayBuffer.sample — 分层比例抽样与全局最大重要性权重归一化",
            ),
        ),
    ),
    ScreenshotSpec(
        filename="code_04_gae_ppo.png",
        title="同策略优势估计与近端策略优化：双掩码 GAE、单次前向复用与 PPO 双裁剪",
        slices=(
            CodeSlice(
                "src/buffers/rollout_buffer.py",
                6,
                17,
                "compute_gae — 严格区分任务终止 (~terminated) 与超时截断 (~(terminated|truncated))",
            ),
            CodeSlice(
                "src/buffers/rollout_buffer.py",
                62,
                71,
                "RolloutBuffer.finish（开头复用段）— 单次前向 GAE 批内后继价值移位复用",
            ),
            CodeSlice(
                "src/agents/ppo.py",
                12,
                30,
                "ppo_objective（核心裁剪段）— 重要性采样概率比裁剪与价值函数悲观裁剪",
            ),
        ),
    ),
    ScreenshotSpec(
        filename="code_05_curiosity_icm_rnd.png",
        title="内在动机探索模块：ICM 逆/前向动力学模型与 RND 随机网络蒸馏",
        slices=(
            CodeSlice(
                "src/models/icm.py",
                32,
                40,
                "ICMModule.forward — 特征空间动作逆预测与目标特征阻断梯度 (stop-gradient)",
            ),
            CodeSlice(
                "src/models/icm.py",
                46,
                56,
                "ICMModule.loss — (1-β) 逆动力学交叉熵与 β 前向预测误差联合目标",
            ),
            CodeSlice(
                "src/models/rnd.py",
                46,
                51,
                "RNDModule.forward — 末帧像素在线标准化与固定随机目标网络蒸馏误差",
            ),
        ),
    ),
    ScreenshotSpec(
        filename="code_06_systems_shm_cam.png",
        title="动作记忆条件化、POSIX 共享内存零拷贝并行采样与中心化 Grad-CAM 归因",
        slices=(
            CodeSlice(
                "src/models/actor_critic.py",
                24,
                37,
                "ActorCriticNet.features & forward — 上一实际动作独热拼接 (-1 重置哨兵) 与双头输出",
            ),
            CodeSlice(
                "src/envs/vec_env.py",
                57,
                67,
                "_publish — 子进程先写入共享内存帧槽与真实末帧区、再经管道发送控制应答",
            ),
            CodeSlice(
                "src/analysis/saliency.py",
                16,
                25,
                "grad_cam（核心梯度加权段）— 平移不变动作优势分数 (z_a - mean z) 空间归因",
            ),
        ),
    ),
)

# Clean academic light-theme palette (high contrast for print & PDF reading)
BG_OUTER = (255, 255, 255)
BG_CARD = (250, 251, 253)
BG_TITLE = (236, 240, 246)
BG_SLICE_HDR = (242, 245, 250)
BG_GUTTER = (244, 246, 250)
BORDER_COLOR = (196, 204, 216)
DIVIDER_COLOR = (216, 222, 231)

COLOR_TEXT = (31, 35, 40)
COLOR_LINENO = (115, 124, 138)
COLOR_COMMENT = (92, 106, 121)
COLOR_KEYWORD = (175, 35, 75)
COLOR_FUNC = (18, 86, 160)
COLOR_CLASS = (145, 72, 12)
COLOR_STRING = (22, 118, 62)
COLOR_NUMBER = (15, 108, 128)
COLOR_OP = (75, 83, 94)
COLOR_HEADER_TEXT = (28, 45, 72)
COLOR_SUBHEADER_TEXT = (52, 73, 104)


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    raise FileNotFoundError(f"None of the font candidates exist: {candidates}")


def _token_color(ttype) -> tuple[int, int, int]:
    if ttype in Comment:
        return COLOR_COMMENT
    if ttype in Keyword:
        return COLOR_KEYWORD
    if ttype in Name.Function or ttype in Name.Magic:
        return COLOR_FUNC
    if ttype in Name.Class or ttype in Name.Decorator:
        return COLOR_CLASS
    if ttype in Name.Builtin or ttype in Name.Builtin.Pseudo:
        return COLOR_NUMBER
    if ttype in String:
        return COLOR_STRING
    if ttype in Number or ttype in Literal:
        return COLOR_NUMBER
    if ttype in Operator or ttype in Punctuation:
        return COLOR_OP
    return COLOR_TEXT


def render_screenshot(spec: ScreenshotSpec) -> Path:
    # 300-DPI target width ~2280 px (~19.3 cm natural, scaled to 0.96\textwidth ~16.8 cm -> ~8.2pt font)
    scale = 2
    font_size = 15 * scale
    hdr_font_size = 15 * scale
    sub_font_size = 13 * scale

    font_mono = _load_font(MONO_CANDIDATES, font_size)
    font_mono_bold = _load_font(MONO_BOLD_CANDIDATES, font_size)
    font_hdr = _load_font(SANS_BOLD_CANDIDATES, hdr_font_size)
    font_sub = _load_font(SANS_BOLD_CANDIDATES, sub_font_size)

    char_bbox = font_mono.getbbox("M")
    char_w = char_bbox[2] - char_bbox[0]
    line_h = int(font_size * 1.44)
    title_h = int(hdr_font_size * 2.05)
    slice_hdr_h = int(sub_font_size * 1.88)
    slice_pad_v = 8 * scale

    gutter_w = int(char_w * 5.6)
    pad_left = int(char_w * 1.3)
    pad_right = int(char_w * 1.8)

    # Read and verify all source lines
    parsed_slices: list[tuple[CodeSlice, list[tuple[int, str]]]] = []
    max_chars = 78
    total_code_lines = 0
    for sl in spec.slices:
        src_path = ROOT / sl.rel_path
        all_lines = src_path.read_text(encoding="utf-8").splitlines()
        if not (1 <= sl.start_line <= sl.end_line <= len(all_lines)):
            raise ValueError(
                f"Invalid line range {sl.start_line}-{sl.end_line} for {sl.rel_path}"
            )
        selected = [
            (lineno, all_lines[lineno - 1])
            for lineno in range(sl.start_line, sl.end_line + 1)
        ]
        for _, text in selected:
            max_chars = max(max_chars, len(text))
        total_code_lines += len(selected)
        parsed_slices.append((sl, selected))

    width = gutter_w + pad_left + int(char_w * (max_chars + 1)) + pad_right
    height = (
        title_h
        + len(parsed_slices) * (slice_hdr_h + 2 * slice_pad_v)
        + total_code_lines * line_h
        + 4 * scale
    )

    img = Image.new("RGB", (width, height), BG_CARD)
    draw = ImageDraw.Draw(img)

    # Top IDE window bar with macOS/editor indicator dots and module title
    draw.rectangle([0, 0, width - 1, title_h], fill=BG_TITLE)
    dot_r = 5 * scale
    dot_y = title_h // 2
    dot_colors = [(228, 104, 98), (236, 186, 78), (98, 190, 108)]
    for idx, col in enumerate(dot_colors):
        cx = 16 * scale + idx * (16 * scale)
        draw.ellipse([cx - dot_r, dot_y - dot_r, cx + dot_r, dot_y + dot_r], fill=col)

    draw.text(
        (68 * scale, (title_h - hdr_font_size) // 2 - 2 * scale),
        spec.title,
        fill=COLOR_HEADER_TEXT,
        font=font_hdr,
    )
    draw.line([(0, title_h), (width, title_h)], fill=BORDER_COLOR, width=scale)

    y = title_h
    lexer = PythonLexer(stripnl=False)

    for s_idx, (sl, lines) in enumerate(parsed_slices):
        if s_idx > 0:
            draw.line([(0, y), (width, y)], fill=BORDER_COLOR, width=scale)
        # File & line-range banner
        draw.rectangle([0, y, width - 1, y + slice_hdr_h], fill=BG_SLICE_HDR)
        badge = f"{sl.rel_path} : L{sl.start_line}–L{sl.end_line}   |   {sl.label}"
        draw.text(
            (16 * scale, y + (slice_hdr_h - sub_font_size) // 2 - 2 * scale),
            badge,
            fill=COLOR_SUBHEADER_TEXT,
            font=font_sub,
        )
        y += slice_hdr_h
        draw.line([(0, y), (width, y)], fill=DIVIDER_COLOR, width=scale)

        block_h = len(lines) * line_h + 2 * slice_pad_v
        draw.rectangle([0, y, gutter_w, y + block_h], fill=BG_GUTTER)
        draw.line(
            [(gutter_w, y), (gutter_w, y + block_h)],
            fill=DIVIDER_COLOR,
            width=scale,
        )

        y += slice_pad_v
        for lineno, raw_line in lines:
            ln_str = f"{lineno:>3d}"
            draw.text(
                (int(char_w * 1.2), y + 2 * scale),
                ln_str,
                fill=COLOR_LINENO,
                font=font_mono,
            )
            x = gutter_w + pad_left
            for ttype, value in lex(raw_line, lexer):
                value = value.rstrip("\r\n")
                if not value:
                    continue
                color = _token_color(ttype)
                use_font = font_mono_bold if ttype in Keyword else font_mono
                # Use CJK fallback font if non-ASCII symbols appear in comments
                if any(ord(ch) > 127 for ch in value) and all(
                    ord(ch) <= 0x03FF for ch in value
                ):
                    pass
                if any(ord(ch) > 0x2E80 for ch in value):
                    use_font = font_sub
                draw.text((x, y + 2 * scale), value, fill=color, font=use_font)
                adv = use_font.getlength(value)
                x += round(adv)
            y += line_h
        y += slice_pad_v

    # Outer border
    draw.rectangle([0, 0, width - 1, height - 1], outline=BORDER_COLOR, width=2 * scale)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / spec.filename
    img.save(out_path, format="PNG", dpi=(300, 300), optimize=True)
    return out_path


def main() -> None:
    for spec in SPECS:
        out = render_screenshot(spec)
        with Image.open(out) as im:
            print(f"Rendered {out.relative_to(ROOT)} ({im.width}x{im.height})")


if __name__ == "__main__":
    main()
