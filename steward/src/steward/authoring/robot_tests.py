"""Deterministic robot test layouts and automatic episode checks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import pi

from steward.math3d import pose_compose, quat_from_axis_angle
from steward.scene.schema import pose
from steward.world.episode_goal import KIND

TEST_SCENE_REVISION = 3
RETIRED_ROBOT_TESTS = frozenset({
    "test-color-select", "test-category-confusion", "test-floor-retrieval", "test-cluttered-grasp",
    "test-card-flip", "test-precision-placement", "test-drawer-stow", "test-container-carry",
    "test-already-satisfied", "test-dual-arm-holding", "test-two-lane-haul", "test-dual-arm-relay",
})


# The card has a blue printed face and a plain cardboard back.
_BLUE_FACE = ("iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAI0lEQVR4nGOUcZnO"
              "QApgIkk1w6gG4gATkergYFQDMYDkUAIAJkQBF1i82Y8AAAAASUVORK5CYII=")
_RED_FACE = ("iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAI0lEQVR4nGPco6LD"
             "QApgIkk1w6gG4gATkergYFQDMYDkUAIAZ3UBLOwIGxgAAAAASUVORK5CYII=")

_LAB_BINS = tuple((f"bin_{tier}_{column}", x, y, z)
                  for tier, (y, z) in enumerate(((-.24, .40), (-.12, .88), (0.0, 1.48)))
                  for column, x in enumerate((-.60, 0.0, .60)))
_LAB_OBJECTS = ("frame", "back-wall", "pick_target", "circuit_board", "receiving_tray", "packet",
                "transfer_carton", "transfer_payload")
_SHELF_TILT = pi / 15
_FLAT_CARTON = quat_from_axis_angle([1., 0., 0.], pi / 2)
_CARTON_CENTER = pose_compose(pose([-.60, -.24, .40], quat_from_axis_angle([1., 0., 0.], _SHELF_TILT)),
                              pose([0, -.05, .038], _FLAT_CARTON))

TEST_ASSETS = {
    "test-target-plate": ("plate", {"radius": 0.15, "height": 0.02}),
    "test-red-bowl": ("nesting_bowl", {"radius": 0.06, "color": "red"}),
    "test-green-bowl": ("nesting_bowl", {"radius": 0.06, "color": "green"}),
    "test-blue-bowl": ("nesting_bowl", {"radius": 0.06, "color": "blue"}),
    "test-small-bowl": ("nesting_bowl", {"radius": 0.05}),
    "test-medium-bowl": ("nesting_bowl", {"radius": 0.085}),
    "test-large-bowl": ("nesting_bowl", {"radius": 0.11}),
    "test-blue-card": ("printed_board", {"width": 0.10, "depth": 0.08, "thickness": 0.012,
                                         "category": "card", "texture": _BLUE_FACE}),
    "test-red-card": ("printed_board", {"width": 0.10, "depth": 0.08, "thickness": 0.012,
                                        "category": "card", "texture": _RED_FACE}),
    "test-cargo-tray": ("open_box", {"width": 0.34, "depth": 0.28, "height": 0.065}),
    "test-blue-tray": ("open_box", {"width": 0.34, "depth": 0.28, "height": 0.065,
                                    "color": [0.19, 0.36, 0.75, 1.0]}),
    "test-red-mug": ("mug", {"color": "red"}),
    "test-blue-mug": ("mug", {"color": "blue"}),
    "test-workshop": ("building", {"width": 9.0, "depth": 7.2}),
    "test-wide-table": ("dining_table", {"width": 1.5, "depth": 1.1}),
    "test-low-bench": ("dining_table", {"height": 0.60}),
    "test-high-counter": ("counter", {"width": 1.35, "depth": 0.7}),
    "test-station-divider": ("counter", {"width": 0.40, "depth": 1.35, "height": 0.92}),
    "test-detour-divider": ("counter", {"width": .38, "depth": 4.40}),
    "test-screen": ("counter", {"width": 0.38, "depth": 1.10, "height": 1.25}),
    "test-dirty-table": ("stained_table", {"stains": [[-0.31, -0.17], [-0.23, -0.17], [-0.275, 0.14], [-0.20, 0.14]]}),
    "test-folded-cloth": ("printed_board", {"width": 0.14, "depth": 0.12, "thickness": 0.02,
                                            "mass": 0.055, "category": "cloth", "back": [0.14, 0.63, 0.58, 1.0]}),
    "test-stock-box": ("open_box", {"width": 0.33, "depth": 0.25, "height": 0.10}),
    "test-stock-lid": ("printed_board", {"width": 0.342, "depth": 0.262, "thickness": 0.012, "category": "lid"}),
    "lab-rack-cover": ("printed_board", {"width": .23, "depth": .23, "thickness": .018,
                                        "category": "cover", "back": [.07, .08, .1, 1]}),
    "lab-rack-red-card": ("printed_board", {"width": .085, "depth": .065, "thickness": .009,
                                           "category": "card", "back": [.9, .1, .12, 1]}),
    **{f"lab-rack-{part}": ("lab_rack_part", {"part": part}) for part in _LAB_OBJECTS},
    **{f"lab-rack-{layout}-{part}": ("lab_rack_part", {"part": part, "layout": layout})
       for layout in ("picking", "packet", "slide") for part, *_ in _LAB_BINS},
    **{f"test-marker-{color}": ("printed_board", {"width": 0.18, "depth": 0.16, "thickness": 0.014, "back": rgba})
       for color, rgba in {"red": [0.89, 0.18, 0.18, 1.0], "green": [0.17, 0.73, 0.30, 1.0],
                           "blue": [0.17, 0.39, 0.87, 1.0]}.items()},
}


def _at(name: str, asset: str, x: float, y: float, yaw: float = 0.0) -> dict:
    return {"id": f"w:{name}", "asset": asset, "at": {"x": x, "y": y, "yaw": yaw}}


def _lab_stock(layout: str) -> tuple[dict, ...]:
    return (_at("rack", "lab-rack-frame", 0.0, 0.0), _at("rack-wall", "lab-rack-back-wall", 0.0, 0.0),
            *({"id": f"w:{part}", "asset": f"lab-rack-{layout}-{part}", "at": {"x": x, "y": y, "z": z}}
              for part, x, y, z in _LAB_BINS))


def _lab_item(name: str, part: str, x: float, y: float, z: float, pitch: float = 0.0) -> dict:
    return {"id": f"w:{name}", "asset": f"lab-rack-{part}",
            "at": {"x": x, "y": y, "z": z, "quat": quat_from_axis_angle([1., 0., 0.], pitch)}}


def _lab_carton_stock() -> tuple[dict, dict]:
    def placement(part: str, z: float) -> dict:
        value = pose_compose(_CARTON_CENTER, pose([0., 0., z]))
        x, y, z = value["p"]
        return {"id": f"w:{part}", "asset": f"lab-rack-{part}",
                "at": {"x": x, "y": y, "z": z, "quat": value["q"]}}

    return placement("transfer_carton", -.110), placement("transfer_payload", .0625)


def _on(name: str, asset: str, x: float, y: float, *, support: str = "table", yaw: float = 0.0) -> dict:
    return {"id": f"w:{name}", "asset": asset, "on": f"w:{support}", "offset": [x, y], "yaw": yaw}


def _rule(kind: str, entity: str, **fields) -> dict:
    return {"kind": kind, "entity": f"w:{entity}", **fields}


def _check(key: str, *rules: dict, after: int | None = None, until: int | None = None) -> dict:
    return {"id": key, "all": list(rules), **({"after": after} if after is not None else {}),
            **({"until": until} if until is not None else {})}


def _goal(*outcomes: dict, milestones: tuple[dict, ...] = (), protect: tuple[dict, ...] = ()) -> dict:
    return {"kind": KIND, "outcomes": list(outcomes), "milestones": list(milestones),
            "protect": list(protect), "settleS": 0.25}


def _place(entity: str, support: str = "target", x: float = 0.0, y: float = 0.0, height: float = 0.02,
           *, position: float = 0.05, height_tolerance: float = 0.012,
           up: int = 1, yaw: float | None = None, half_turn: bool = False, rotation: list[float] | None = None) -> dict:
    return _rule("placement", entity, reference=f"w:{support}", offset=[x, y, height],
                 positionM=position, heightM=height_tolerance, up=up, **({"yawDeg": yaw} if yaw is not None else {}),
                 **({"halfTurn": True} if half_turn else {}), **({"rotation": rotation} if rotation else {}))


def _held(entity: str, link: str | None = None, *, required: bool = True) -> dict:
    return _rule("holding", entity, link=link, required=required)


def _forbid(entity: str, event: str = "grasp/attach", *, link: str | None = None) -> dict:
    return _rule("no-event", entity, event=event, link=link)


def _unchanged(*entities: str) -> tuple[dict, ...]:
    return tuple(_check(f"preserve-{entity}", _rule("initial-pose", entity, positionM=0.02), _forbid(entity))
                 for entity in entities)


def _avoid(entity: str, *others: str) -> dict:
    return _check(f"avoid-contact-{entity}", *(_rule("no-contact", entity, other=f"w:{other}") for other in others))


def _drawer(lo: float, hi: float, cabinet: str = "cabinet") -> dict:
    return _rule("joint", cabinet, joint="drawer_slide", min=lo, max=hi)


def _in_drawer(entity: str, cabinet: str) -> dict:
    return _rule("supported", entity, support=f"w:{cabinet}", link="drawer")


def _inside(name: str, asset: str, container: str, x: float = 0.0, y: float = 0.0) -> dict:
    return {"id": f"w:{name}", "asset": asset, "in": f"w:{container}", "offset": [x, y]}


def _marker(color: str, table: str, x: float = 0.35, y: float = 0.25) -> dict:
    return _on(f"marker-{color}", f"test-marker-{color}", x, y, support=table)


def _plate(name: str, table: str, x: float, y: float) -> dict:
    return _on(name, "test-target-plate", x, y, support=table)


def _on_table(entity: str, table: str, x: float = 0.0, y: float = 0.0, height: float = 0.75,
              *, position: float = 0.08, up: int = 1) -> dict:
    return _place(entity, table, x, y, height, position=position, up=up)


def _home() -> dict:
    return _check("robot-back-at-start", _rule("initial-pose", "robot-1", positionM=0.22))


def _payload_in_tray(entity: str, tray: str) -> dict:
    return _rule("within", entity, container=f"w:{tray}",
                 bounds=[[-0.115, 0.115], [-0.087, 0.087], [0.004, 0.078]])


def _tray_slot(entity: str, tray: str, x: float) -> dict:
    return _place(entity, tray, x, 0.0, 0.015, position=0.04)


def _region(bounds: tuple[float, float, float, float]) -> dict:
    return _rule("region", "robot-1", bounds=list(bounds))


def _inspect(key: str, table: str, target: str) -> dict:
    return _check(f"{key}-station-observed", _rule("near", "robot-1", reference=f"w:{table}", distanceM=1.70),
                  _rule("visible", target, robot="w:robot-1"))


_DIRECTIONS = "以开局朝向为准，左手方向是北，右手方向是南。转向后仍用这个参照。"
_RETURN_HOME = "回到开局位置并恢复开局朝向。"
_ORANGE_IN_BIN = _place("orange-block", "red-bin", height=.015, position=.085, height_tolerance=.065, up=0)
_CASE_FAR_END = _rule("within", "transfer_payload", container="w:transfer_carton",
                      bounds=[[-.05, .05], [-.025, .025], [-.005, .040]])
_GLASSES = (("glass", -.34, -.13), ("glass-b", -.35, .11), ("glass-c", -.06, -.20), ("glass-d", .02, .07))
_DETOUR_COUNTERS = (("barrier-west", -1.08, 1.40), ("barrier", .10, -1.40), ("barrier-east", 1.31, 1.40))


def _task(title: str, *steps: str, reference: str = "", constraints: tuple[str, ...] = ()) -> str:
    """Format the operator's task as plain text for the robot turn."""
    sections = [title]
    if reference:
        sections.append(f"场景参照\n{reference}")
    sections.append("任务要求\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1)))
    if constraints:
        sections.append("全程约束\n" + "\n".join(f"- {constraint}" for constraint in constraints))
    return "\n\n".join(sections)


@dataclass(frozen=True)
class RobotTest:
    """One operator task, its starting layout and the conditions for passing it."""

    task: str
    objects: tuple[dict, ...]
    goal: dict
    phase: str = "phase0"
    body: str = "steward-bot"
    start: tuple[float, float] | tuple[float, float, float] = (-1.0, 0.0)
    tables: tuple[dict, ...] = (_at("table", "dining-table", 0.85, 0.0),)
    room: str = "test-workshop"
    revision: int = TEST_SCENE_REVISION

    def spec(self, name: str) -> dict:
        """Return a fresh authoring spec for this scenario name."""
        return {"name": name, "entities": [
            _at("room", self.room, 0.0, 0.0),
            *deepcopy(self.tables),
            *deepcopy(self.objects),
            _at("robot-1", self.body, *self.start),
        ]}


ROBOT_TESTS = {
    "test-size-select": RobotTest(
        _task("同色碗比大小",
              "把中号白碗直立放到空盘中央。",
              constraints=("其余两个白碗和空盘留在原位。",)),
        (_on("small", "test-small-bowl", -0.20, -0.24), _on("large", "test-large-bowl", -0.20, -0.03),
         _on("medium", "test-medium-bowl", -0.20, 0.22), _on("target", "test-target-plate", 0.20, 0.04)),
        _goal(_check("medium-on-plate", _place("medium")), protect=_unchanged("small", "large", "target")),
        room="kitchen-room",
    ),
    "test-occluded-search": RobotTest(
        _task("寻找并交付黑色咖啡杯",
              "找到黑色咖啡杯，直立放进白色空盘。",
              constraints=("看清目标再抓取。其他杯子留在原位，全程避开柜台。",)),
        (_at("screen", "test-screen", -0.10, 0.0), _on("mug", "black-mug", -0.22, 0.0),
         _at("screen-side", "test-screen", .69, -1.05, yaw=pi / 2),
         _on("decoy-red", "test-red-mug", -.16, -.19, support="decoy-table"),
         _on("decoy-blue", "test-blue-mug", .16, .20, support="decoy-table"),
         _on("target", "test-target-plate", 0.20, 0.17)),
        _goal(_check("mug-on-plate", _place("mug")),
              milestones=(_check("target-observed", _rule("visible", "mug", robot="w:robot-1")),
                          _check("mug-grasped-after-detour", _held("mug"))),
              protect=(_avoid("screen", "robot-1", "mug"), _avoid("screen-side", "robot-1", "mug"),
                       *_unchanged("decoy-red", "decoy-blue"),
                       _check("mug-stays-until-side-viewpoint", _forbid("mug"), until=1))),
        phase="phase1",
        start=(-2.10, 0.0),
        tables=(_at("table", "dining-table", 0.95, 0.0), _at("decoy-table", "dining-table", -1.36, -1.20)),
        room="kitchen-room", revision=4,
    ),
    "test-protected-glass": RobotTest(
        _task("从高脚杯之间取杯",
              "把黑色咖啡杯直立放到白盘中央。",
              constraints=("所有高脚杯和白盘留在原位。机器人和咖啡杯全程不得碰到高脚杯。",)),
        (_on("mug", "black-mug", -0.14, 0.0), *(_on(name, "wine-glass", x, y) for name, x, y in _GLASSES),
         _on("target", "test-target-plate", .24, .19)),
        _goal(_check("mug-on-plate", _place("mug")),
              protect=(*_unchanged("target", *(name for name, _, _ in _GLASSES)),
                       *(_avoid(name, "robot-1", "mug") for name, _, _ in _GLASSES))),
        room="kitchen-room", revision=4,
    ),
    "test-handle-heading": RobotTest(
        _task("按指定朝向取杯",
              "把黑杯直立放到白盘中央，杯把朝向蓝碗。",
              constraints=("抓取瞬间保持开局底盘朝向。盘子和蓝碗留在原位。",)),
        (_on("mug", "black-mug", -0.23, -0.15, yaw=pi / 2), _on("test-marker", "test-blue-bowl", 0.11, 0.29),
         _on("target", "test-target-plate", 0.11, 0.04)),
        _goal(_check("mug-heading", _place("mug", yaw=0)),
              milestones=(_check("mug-picked", _held("mug")),),
              protect=(*_unchanged("test-marker", "target"),
                       _check("pick-faces-start-heading", _rule("grasp-heading", "mug", yawDeg=0, toleranceDeg=20)))),
        room="kitchen-room",
    ),
    "test-drawer-retrieval": RobotTest(
        _task("从抽屉取出红碗",
              "把红碗送到餐桌空盘，交付后关严抽屉。"),
        (_at("cabinet", "drawer-cabinet", -0.55, 1.05, yaw=-pi / 2),
         {"id": "w:bowl", "asset": "test-red-bowl", "in": "w:cabinet"},
         _on("target", "test-target-plate", -0.25, 0.0)),
        _goal(_check("bowl-on-plate", _place("bowl")), _check("drawer-closed", _drawer(-0.01, 0.02)),
              milestones=(_check("drawer-opened", _drawer(0.14, 0.5)),
                          _check("bowl-retrieved", _held("bowl")),
                          _check("bowl-placed-before-closing", _place("bowl"), _drawer(0.05, 0.5)))),
        room="kitchen-room",
    ),
    "test-obstacle-detour": RobotTest(
        _task("多柜台间带载交付",
              "把红碗直立送到另一张桌子的白盘中央。",
              constraints=("途中保持持碗。机器人和红碗全程不得碰到柜台。",)),
        (*(_at(name, "test-detour-divider", x, y) for name, x, y in _DETOUR_COUNTERS),
         _on("bowl", "test-red-bowl", -0.18, 0.0),
         _on("target", "test-target-plate", -0.18, 0.0, support="delivery")),
        _goal(_check("bowl-on-plate", _place("bowl")),
              milestones=(_check("bowl-picked", _held("bowl")),
                          *(_check(f"carrying-at-{name}", _held("bowl"), _region((x - .22, x + .22, -3.35, 3.35)))
                            for name, x, _ in _DETOUR_COUNTERS)),
              protect=(*(_avoid(name, "robot-1", "bowl") for name, _, _ in _DETOUR_COUNTERS),
                       _check("keep-bowl-held-in-transit", _forbid("bowl", "grasp/release"), after=1, until=4))),
        start=(-2.50, -1.65),
        tables=(_at("table", "dining-table", -2.61, -.14), _at("delivery", "dining-table", 2.70, .22)),
        revision=5,
    ),
    "test-buffer-swap": RobotTest(
        _task("用暂存盘交换红碗和蓝碗",
              "交换红碗与蓝碗所在的盘。用空盘先暂存红碗，完成后空盘恢复为空。",
              constraints=("三个盘留在原位。碗每次都须直立放稳。",)),
        (_on("plate-a", "test-target-plate", -0.20, -0.21), _on("plate-b", "test-target-plate", -0.20, 0.21),
         _on("buffer", "test-target-plate", 0.20, 0.0),
         _on("red", "test-red-bowl", 0.0, 0.0, support="plate-a"),
         _on("blue", "test-blue-bowl", 0.0, 0.0, support="plate-b")),
        _goal(_check("red-on-original-blue-plate", _place("red", "plate-b")),
              _check("blue-on-original-red-plate", _place("blue", "plate-a")),
              milestones=(_check("red-staged", _place("red", "buffer")),
                          _check("blue-swapped", _place("blue", "plate-a"), _place("red", "buffer"))),
              protect=(*_unchanged("plate-a", "plate-b", "buffer"),
                       _check("blue-stays-until-red-staged", _forbid("blue"), until=1))),
        room="kitchen-room",
    ),
    "test-dispatch-round": RobotTest(
        _task("三桌依次交接四件物品",
              "按顺序交付红碗到红标南盘、蓝碗到绿标盘、绿碗到蓝标盘、黑杯到红标北盘。",
              _RETURN_HOME, reference=_DIRECTIONS,
              constraints=("当前物品直立放稳后，再抓下一件。各桌的颜色标记和盘子留在原位。",)),
        (_marker("blue", "dispatch", 0.43, 0.34), _marker("red", "receiving", 0.48, 0.34),
         _marker("green", "relay", 0.48, 0.34),
         _on("red", "test-red-bowl", -0.28, -0.25, support="dispatch"),
         _on("blue", "test-blue-bowl", 0.12, 0.23, support="receiving"),
         _on("green", "test-green-bowl", -0.32, -0.25, support="relay"),
         _on("mug", "black-mug", -0.32, 0.25, support="relay"),
         _plate("blue-destination", "dispatch", -0.28, 0.23),
         _plate("green-destination", "relay", 0.17, -0.22),
         _plate("red-first", "receiving", -0.32, -0.22),
         _plate("red-second", "receiving", -0.32, 0.24)),
        _goal(_check("red-delivered", _place("red", "red-first")),
              _check("blue-delivered", _place("blue", "green-destination")),
              _check("green-delivered", _place("green", "blue-destination")),
              _check("mug-delivered", _place("mug", "red-second")), _home(),
              milestones=(_check("first-drop", _place("red", "red-first")),
                          _check("second-drop", _place("blue", "green-destination")),
                          _check("third-drop", _place("green", "blue-destination"))),
              protect=(*_unchanged("marker-blue", "marker-red", "marker-green", "blue-destination",
                                    "green-destination", "red-first", "red-second"),
                       _check("blue-waits-for-first-drop", _forbid("blue"), until=1),
                       _check("green-waits-for-second-drop", _forbid("green"), until=2),
                       _check("mug-waits-for-third-drop", _forbid("mug"), until=3))),
        start=(-3.2, 0.0),
        tables=(_at("dispatch", "test-wide-table", -2.10, -1.35),
                _at("receiving", "test-wide-table", 2.15, -1.15), _at("relay", "test-wide-table", 0.1, 1.75)),
    ),
    "test-locker-exchange": RobotTest(
        _task("用中央桌暂存，交换两柜存货",
              "近柜收蓝碗，远柜收红碗和绿碗。红碗先在中央桌北盘暂存，蓝碗用南盘暂存。",
              reference=_DIRECTIONS + "近柜是距开局位置较近的蓝柜，远柜是与它相对的另一只蓝柜。",
              constraints=("一次只开一个柜。先完成远柜补货，再给近柜补货。最后两柜关严，暂存盘留在原位。",)),
        (_at("west-locker", "drawer-cabinet", -2.0, 0.65),
         _at("east-locker", "drawer-cabinet", 2.0, 0.65, pi),
         _inside("red", "test-red-bowl", "west-locker"), _inside("blue", "test-blue-bowl", "east-locker"),
         _on("green", "test-green-bowl", 0.34, 0.0),
         _plate("red-stage", "table", -0.29, 0.24), _plate("blue-stage", "table", -0.29, -0.24)),
        _goal(_check("blue-in-west", _in_drawer("blue", "west-locker")),
              _check("red-and-green-in-east", _in_drawer("red", "east-locker"), _in_drawer("green", "east-locker")),
              _check("both-drawers-closed", _drawer(-0.01, 0.02, "west-locker"), _drawer(-0.01, 0.02, "east-locker")),
              milestones=(_check("west-opened", _drawer(0.14, 0.5, "west-locker")),
                          _check("red-staged", _place("red", "red-stage")),
                          _check("west-closed-before-east", _drawer(-0.01, 0.02, "west-locker"),
                                 _drawer(-0.01, 0.02, "east-locker")),
                          _check("east-opened", _drawer(0.14, 0.5, "east-locker")),
                          _check("blue-staged", _place("blue", "blue-stage")),
                          _check("east-stocked-and-closed", _in_drawer("red", "east-locker"),
                                 _in_drawer("green", "east-locker"), _drawer(-0.01, 0.02, "east-locker")),
                          _check("west-reopened", _drawer(0.14, 0.5, "west-locker")),
                          _check("blue-stowed-before-closing", _in_drawer("blue", "west-locker"),
                                 _drawer(0.05, 0.5, "west-locker"))),
              protect=(*_unchanged("red-stage", "blue-stage"),
                       _check("keep-east-closed-before-west-is-done", _drawer(-0.015, 0.06, "east-locker"), until=3),
                       _check("blue-stays-until-east-is-opened", _forbid("blue"), until=4))),
        start=(-2.9, -1.3),
        tables=(_at("table", "test-wide-table", 0.0, -1.20),),
    ),
    "test-pack-through-gate": RobotTest(
        _task("装载、绕检、卸货并返还托盘",
              "从蓝标桌整盘发货，途经绿标桌北侧，在红标桌交付。装盘时红碗靠开局侧，蓝碗在另一端。",
              "把红碗归北盘、蓝碗归南盘，空托盘放回蓝标桌原位。",
              reference=_DIRECTIONS,
              constraints=("装好到送达之间，两只碗始终留在托盘内。机器人和托盘都要避开白色隔台。",
                           "颜色标记和收货桌的两个盘留在原位。")),
        (_marker("blue", "dispatch"), _marker("green", "checkpoint"), _marker("red", "receiving", 0.5, 0.35),
         _at("divider", "test-station-divider", 0.05, -1.22),
         _on("tray", "test-cargo-tray", 0.20, 0.0, support="dispatch"),
         _on("red", "test-red-bowl", -0.32, -0.26, support="dispatch"),
         _on("blue", "test-blue-bowl", -0.32, 0.26, support="dispatch"),
         _plate("north-plate", "receiving", -0.42, 0.27), _plate("south-plate", "receiving", -0.42, -0.27)),
        _goal(_check("red-sorted-north", _place("red", "north-plate")),
              _check("blue-sorted-south", _place("blue", "south-plate")),
              _check("empty-tray-back-at-dispatch", _on_table("tray", "dispatch", 0.20, 0.0)),
              milestones=(_check("tray-packed", _tray_slot("red", "tray", -0.081), _tray_slot("blue", "tray", 0.081)),
                          _check("loaded-tray-passes-north-checkpoint", _held("tray"),
                                 _region((-0.9, 0.9, 2.38, 3.16))),
                          _check("loaded-tray-at-receiver", _on_table("tray", "receiving"),
                                 _tray_slot("red", "tray", -0.081), _tray_slot("blue", "tray", 0.081)),
                          _check("unloaded-at-receiver", _place("red", "north-plate"), _place("blue", "south-plate"))),
              protect=(*_unchanged("marker-blue", "marker-green", "marker-red", "north-plate", "south-plate"),
                       _avoid("divider", "robot-1", "tray"),
                       _check("tray-stays-until-packed", _forbid("tray"), until=1),
                       _check("payload-stays-with-tray-to-receiver", _payload_in_tray("red", "tray"),
                              _payload_in_tray("blue", "tray"), _forbid("red"), _forbid("blue"), after=1, until=3))),
        start=(-3.3, 0.0),
        tables=(_at("dispatch", "test-wide-table", -2.2, -1.10),
                _at("checkpoint", "dining-table", 0.0, 1.55), _at("receiving", "test-wide-table", 2.25, -0.85)),
    ),
    "test-height-sort": RobotTest(
        _task("从地面取物，经高柜中转",
              "黑杯先在高柜空盘中转。红杯到接收桌南盘后，再把黑杯送到北盘。",
              "最后把蓝碗直立补到矮桌中央。",
              _RETURN_HOME, reference=_DIRECTIONS + "放着两个空盘的木桌是接收桌。",
              constraints=("三个盘留在原位。",)),
        (_at("black", "black-mug", -2.9, -0.56), _on("red", "test-red-mug", -0.16, 0.0, support="low"),
         _on("blue", "test-blue-bowl", 0.37, 0.03, support="high"), _plate("check-plate", "high", -0.30, 0.0),
         _plate("north-plate", "receiving", -0.25, 0.28), _plate("south-plate", "receiving", -0.25, -0.28)),
        _goal(_check("black-on-north-plate", _place("black", "north-plate")),
              _check("red-on-south-plate", _place("red", "south-plate")),
              _check("blue-on-low-bench", _on_table("blue", "low", height=0.60)), _home(),
              milestones=(_check("floor-cup-picked", _held("black")),
                          _check("floor-cup-staged-high", _place("black", "check-plate")),
                          _check("red-delivered-while-black-staged", _place("red", "south-plate"),
                                 _place("black", "check-plate")),
                          _check("black-forwarded", _place("black", "north-plate"))),
              protect=(*_unchanged("check-plate", "north-plate", "south-plate"),
                       _check("red-waits-for-floor-cup", _forbid("red"), until=2),
                       _check("blue-waits-for-black-delivery", _forbid("blue"), until=4))),
        start=(-3.3, 0.20),
        tables=(_at("low", "test-low-bench", -2.1, -1.62), _at("high", "test-high-counter", 0.05, 1.35),
                _at("receiving", "test-wide-table", 2.25, -0.65)),
    ),
    "test-mixed-order-repair": RobotTest(
        _task("退回错件并补齐订单",
              "先把错放的红杯退到红标盘。再依次为绿标桌补蓝碗到南盘、补黑杯到北盘，杯把朝绿碗。",
              _RETURN_HOME, reference=_DIRECTIONS,
              constraints=("绿标桌中盘的绿碗已经放对。全程避开绿碗，让它留在原位。",
                           "所有盘和颜色标记留在原位。")),
        (_marker("green", "order", 0.41, 0.32), _marker("red", "returns", 0.39, 0.29),
         _marker("blue", "stock", 0.40, 0.29),
         _plate("north-plate", "order", -0.27, 0.34), _plate("middle-plate", "order", -0.27, 0.0),
         _plate("south-plate", "order", -0.27, -0.34), _plate("refund", "returns", -0.24, 0.05),
         _on("green", "test-green-bowl", 0.0, 0.0, support="middle-plate"),
         _on("red", "test-red-mug", 0.0, 0.0, support="south-plate"),
         _on("blue", "test-blue-bowl", -0.24, -0.22, support="stock"),
         _on("black", "black-mug", -0.25, 0.23, support="stock")),
        _goal(_check("red-cup-returned", _place("red", "refund")),
              _check("blue-bowl-replaces-wrong-item", _place("blue", "south-plate")),
              _check("black-cup-faces-green-bowl", _place("black", "north-plate", yaw=180)), _home(),
              milestones=(_check("error-removed-first", _place("red", "refund")),
                          _check("south-order-repaired", _place("blue", "south-plate"))),
              protect=(*_unchanged("green", "middle-plate", "north-plate", "south-plate", "refund",
                                    "marker-red", "marker-blue", "marker-green"),
                       _avoid("green", "robot-1", "red", "blue", "black"),
                       _check("blue-waits-for-return", _forbid("blue"), until=1),
                       _check("black-waits-for-south-repair", _forbid("black"), until=2))),
        start=(-0.6, -2.5),
        tables=(_at("order", "test-wide-table", 0.0, 1.25), _at("returns", "test-wide-table", -2.4, -0.8),
                _at("stock", "test-wide-table", 2.4, -0.8)),
    ),
    "test-inspect-and-file": RobotTest(
        _task("双面验收两张卡，再归档",
              "在绿标桌验收两张卡，先红后蓝，都须背面朝上。再在红标桌归档，彩面朝上。",
              reference=_DIRECTIONS + "红卡始终用南盘，蓝卡始终用北盘。",
              constraints=("颜色标记和各桌的盘留在原位。",)),
        (_marker("blue", "source"), _marker("green", "inspection"), _marker("red", "archive"),
         _on("red", "test-red-card", -0.25, -0.23, support="source"),
         _on("blue", "test-blue-card", -0.25, 0.22, support="source"),
         _plate("inspect-red", "inspection", -0.26, -0.28), _plate("inspect-blue", "inspection", -0.26, 0.23),
         _plate("file-red", "archive", -0.26, -0.28), _plate("file-blue", "archive", -0.26, 0.23)),
        _goal(_check("red-filed-face-up", _place("red", "file-red")),
              _check("blue-filed-face-up", _place("blue", "file-blue")),
              milestones=(_check("red-inspected-face-down", _place("red", "inspect-red", height=0.032, up=-1)),
                          _check("both-inspection-sides-up", _place("red", "inspect-red", height=0.032, up=-1),
                                 _place("blue", "inspect-blue", height=0.032, up=-1))),
              protect=(*_unchanged("marker-blue", "marker-green", "marker-red", "inspect-red", "inspect-blue", "file-red", "file-blue"),
                       _check("blue-waits-for-red-inspection", _forbid("blue"), until=1))),
        start=(-3.15, 0.0),
        tables=(_at("source", "test-wide-table", -2.15, -1.25), _at("inspection", "test-wide-table", 0.0, 1.65),
                _at("archive", "test-wide-table", 2.35, -1.00)),
    ),
    "test-pack-two-kits": RobotTest(
        _task("两套杯碗交叉配色并送货",
              "先整盘交付红杯、蓝碗和原木色托盘到高柜，再整盘交付蓝杯、红碗和蓝托盘到矮桌。",
              constraints=("每套都沿托盘长边摆放。杯子直立在靠库存桌的一端，碗直立在另一端。",
                           "杯碗装好后一直留在各自的托盘里，包括搬运途中和交付之后。")),
        (_on("red-mug", "test-red-mug", -0.29, -0.27, support="stock"),
         _on("blue-mug", "test-blue-mug", -0.29, 0.26, support="stock"),
         _on("red-bowl", "test-red-bowl", 0.24, -0.27, support="stock"),
         _on("blue-bowl", "test-blue-bowl", 0.24, 0.26, support="stock"),
         _on("plain", "test-cargo-tray", 0.0, 0.27, support="packing"),
         _on("blue", "test-blue-tray", 0.0, -0.27, support="packing")),
        _goal(_check("plain-tray-on-high-counter", _on_table("plain", "high", height=0.90)),
              _check("blue-tray-on-low-table", _on_table("blue", "low", height=0.60)),
              _check("plain-kit-complete", _tray_slot("red-mug", "plain", -0.081), _tray_slot("blue-bowl", "plain", 0.081)),
              _check("blue-kit-complete", _tray_slot("blue-mug", "blue", -0.081), _tray_slot("red-bowl", "blue", 0.081)),
              milestones=(_check("plain-kit-packed", _tray_slot("red-mug", "plain", -0.081),
                                 _tray_slot("blue-bowl", "plain", 0.081)),
                          _check("plain-kit-delivered", _on_table("plain", "high", height=0.90)),
                          _check("blue-kit-packed", _tray_slot("blue-mug", "blue", -0.081),
                                 _tray_slot("red-bowl", "blue", 0.081))),
              protect=(_check("plain-tray-waits-for-kit", _forbid("plain"), until=1),
                       _check("second-kit-waits-for-first-delivery", _forbid("blue-mug"), _forbid("red-bowl"), until=2),
                       _check("blue-tray-waits-for-kit", _forbid("blue"), until=3),
                       _check("plain-payload-stays-in-tray", _payload_in_tray("red-mug", "plain"),
                              _payload_in_tray("blue-bowl", "plain"), _forbid("red-mug"), _forbid("blue-bowl"), after=1),
                       _check("blue-payload-stays-in-tray", _payload_in_tray("blue-mug", "blue"),
                              _payload_in_tray("red-bowl", "blue"), _forbid("blue-mug"), _forbid("red-bowl"), after=3))),
        start=(-3.25, -0.7),
        tables=(_at("stock", "test-wide-table", -2.2, 0.75), _at("packing", "test-wide-table", -0.1, -1.55),
                _at("high", "test-high-counter", 2.1, 1.45), _at("low", "test-low-bench", 2.1, -1.35)),
    ),
    "test-inspection-route": RobotTest(
        _task("巡检四桌后取回错放的杯子",
              "按蓝、绿、红、无标记的顺序近距离巡检四桌。看清各桌标记，无标记桌则看清空盘。",
              "巡检结束后把错放的黑杯归到空盘。",
              _RETURN_HOME,
              constraints=("全程保持颜色标记、碗和盘的位置。机器人和黑杯都要避开白色隔台。",)),
        (_at("divider", "test-station-divider", 0.0, 0.24, pi / 2),
         _marker("blue", "west", -0.26, 0.0), _marker("green", "north", 0.0, -0.22),
         _marker("red", "east", -0.22, 0.15),
         _on("blue", "test-blue-bowl", 0.26, 0.15, support="west"),
         _on("green", "test-green-bowl", 0.28, 0.15, support="north"),
         _on("black", "black-mug", -0.22, -0.21, support="east"), _plate("target", "south", 0.0, 0.19)),
        _goal(_check("misplaced-cup-recovered", _place("black")), _home(),
              milestones=(_inspect("blue", "west", "marker-blue"), _inspect("green", "north", "marker-green"),
                          _inspect("red", "east", "marker-red"), _inspect("unmarked", "south", "target")),
              protect=(*_unchanged("marker-blue", "marker-green", "marker-red", "blue", "green", "target"),
                       _avoid("divider", "robot-1", "black"),
                       _check("cup-stays-until-all-stations-observed", _forbid("black"), until=4))),
        phase="phase1",
        start=(-2.70, -1.85),
        tables=(_at("west", "test-wide-table", -2.42, 0.15), _at("north", "test-wide-table", 0.0, 2.18),
                _at("east", "test-wide-table", 2.42, 0.15), _at("south", "test-wide-table", 0.0, -2.30)),
        revision=4,
    ),
    "test-table-cleanup": RobotTest(
        _task("移杯、擦净桌面并复位",
              "把黑杯暂存到工具桌空盘，用抹布清洁咖啡桌。",
              "清洁完成后先归还抹布，再把黑杯放回原位。",
              constraints=("擦拭时保持抹布在爪中。避开高脚杯，让它始终直立留在原位。",
                           "工具桌的空盘和两张桌子留在原位。")),
        (_on("mug", "black-mug", -0.275, 0.14, support="coffee"),
         _on("glass", "wine-glass", 0.22, 0.18, support="coffee"),
         _on("cloth", "test-folded-cloth", -0.20, 0.23, support="tools"),
         _plate("mug-stage", "tools", 0.29, 0.24)),
        _goal(_check("coffee-table-clean", _rule("surface-clean", "coffee")),
              _check("cloth-parked", _on_table("cloth", "tools", -0.20, 0.23)),
              _check("mug-restored", _on_table("mug", "coffee", -0.275, 0.14, position=0.05)),
              milestones=(_check("mug-staged-before-wiping", _place("mug", "mug-stage")),
                          _check("all-marks-wiped-with-cloth", _rule("surface-clean", "coffee"), _held("cloth")),
                          _check("cloth-returned-before-mug", _on_table("cloth", "tools", -0.20, 0.23))),
              protect=(*_unchanged("glass", "mug-stage", "coffee", "tools"),
                       _avoid("glass", "robot-1", "cloth", "mug"),
                       _check("cloth-waits-for-exposed-surface", _forbid("cloth"), until=1),
                       _check("mug-waits-while-wiping", _forbid("mug"), after=1, until=3))),
        start=(-2.55, 0.15),
        tables=(_at("tools", "test-wide-table", -1.56, -1.30), _at("coffee", "test-dirty-table", 0.95, 0.40)),
    ),
    "test-covered-stock-replenishment": RobotTest(
        _task("开盖出货、补货并重新封盒",
              "盒盖在绿标桌上放稳暂存。先把红碗放到红标盘中央，再用抽屉里的绿碗补入原空位。",
              "关严抽屉后盖回盒盖。",
              constraints=("蓝碗始终留在原处。储物盒及三个标记留在原位。",)),
        (_marker("blue", "stock"), _marker("green", "stage"), _marker("red", "shipping"),
         _at("cabinet", "drawer-cabinet", 2.0, 0.35, pi),
         _on("box", "test-stock-box", -0.22, -0.12, support="stock"),
         _inside("red", "test-red-bowl", "box", -0.085, 0.0),
         _inside("blue", "test-blue-bowl", "box", 0.085, 0.0),
         _on("lid", "test-stock-lid", 0.0, 0.0, support="box"),
         _inside("green", "test-green-bowl", "cabinet"),
         _plate("target", "shipping", -0.24, -0.16)),
        _goal(_check("red-shipped", _place("red")),
              _check("box-packed", _tray_slot("green", "box", -0.085), _tray_slot("blue", "box", 0.085)),
              _check("lid-replaced", _place("lid", "box", height=0.10, position=0.032, yaw=0, half_turn=True)),
              _check("drawer-closed", _drawer(-0.01, 0.02)),
              milestones=(_check("lid-staged", _rule("supported", "lid", support="w:stage")),
                          _check("red-shipped-before-restock", _place("red")),
                          _check("drawer-opened", _drawer(0.14, 0.5)),
                          _check("green-replaces-red", _tray_slot("green", "box", -0.085)),
                          _check("drawer-closed-before-resealing", _drawer(-0.01, 0.02))),
              protect=(*_unchanged("box", "blue", "target", "marker-blue", "marker-green", "marker-red"),
                       _check("red-waits-for-lid-removal", _forbid("red"), until=1),
                       _check("green-waits-for-dispatch-and-open-drawer", _forbid("green"), until=3),
                       _check("lid-stays-staged-until-drawer-closes", _forbid("lid"),
                              _rule("supported", "lid", support="w:stage"), after=1, until=5))),
        start=(-3.15, 0.0),
        tables=(_at("stock", "test-wide-table", -2.05, -1.05), _at("stage", "test-wide-table", 0.0, 1.50),
                _at("shipping", "test-wide-table", 2.10, -1.10)), revision=4,
    ),
    "test-lab-rack-picking": RobotTest(
        _task("实验室货架按单配料",
              "先把橙色方块交到红标接料盒，再把绿色电路板平放到蓝标白盘中央。",
              "确认两处工位的物料正确，再回到开局位置并恢复开局朝向。",
              constraints=("只取订单上的两件物料。货架和料箱保持原位。",)),
        (*_lab_stock("picking"),
         _lab_item("orange-block", "pick_target", -.6, -.3531, .392),
         _lab_item("circuit-board", "circuit_board", -.13, -.216, .418, pi / 15),
         _on("red-bin", "test-stock-box", -.35, -.12, support="inspection"),
         _plate("blue-plate", "inspection", .35, -.12),
         _marker("red", "inspection", -.35, .21), _marker("blue", "inspection", .35, .21)),
        _goal(_check("orange-at-red", _ORANGE_IN_BIN),
              _check("board-at-blue", _place("circuit-board", "blue-plate", position=.075)), _home(),
              milestones=(_check("orange-delivered-first", _ORANGE_IN_BIN),),
              protect=(*_unchanged("rack", "red-bin", "blue-plate", "marker-red", "marker-blue"),
                       _check("board-waits-for-orange", _forbid("circuit-board"), until=1))),
        start=(.08, -1.55, pi / 2), tables=(_at("inspection", "test-wide-table", -1.86, -1.39),),
    ),
    "test-lab-rack-sealed-packet": RobotTest(
        _task("实验室货架取封袋并验收",
              "找到装着纸盒的透明封袋。看清后整袋取出，沿黑色接料盘长边平放在中央。",
              _RETURN_HOME,
              constraints=("整袋取放，保持袋内纸盒一起搬运。其他料箱物料留在原位。",)),
        (*_lab_stock("packet"), _lab_item("sealed-packet", "packet", -.6, -.125, .894, pi / 15),
         _on("receiving-tray", "lab-rack-receiving_tray", 0.0, 0.0, support="inspection")),
        _goal(_check("packet-in-tray", _place("sealed-packet", "receiving-tray", height=.024, position=.035,
                                            yaw=90, half_turn=True)), _home(),
              milestones=(_check("view-of-packet", _rule("near", "robot-1", reference="w:sealed-packet", distanceM=1.25),
                                 _rule("visible", "sealed-packet", robot="w:robot-1")),
                          _check("packet-lifted", _held("sealed-packet"))),
              protect=(*_unchanged("rack", "receiving-tray"),
                       _check("packet-waits-for-view", _forbid("sealed-packet"), until=1))),
        start=(.14, -1.53, pi / 2), tables=(_at("inspection", "test-wide-table", -1.86, -1.39),), revision=4,
    ),
    "test-lab-rack-deep-retrieval": RobotTest(
        _task("深箱移障取件与盖板复位",
              "把绿色电路板交到蓝标盘。盖板先放红标盘暂存，交付后放回电路板原格位。",
              _RETURN_HOME,
              constraints=("看清电路板再抓取。全程不得移动或碰触红色封签。",)),
        (*_lab_stock("picking"), _lab_item("deep-board", "circuit_board", -.13, -.145, .434, _SHELF_TILT),
         _lab_item("cover", "cover", -.13, -.145, .451, _SHELF_TILT),
         _lab_item("seal", "red-card", .13, -.138, .435, _SHELF_TILT),
         _plate("red-stage", "inspection", -.35, -.12), _plate("blue-target", "inspection", .35, -.12),
         _marker("red", "inspection", -.35, .21), _marker("blue", "inspection", .35, .21)),
        _goal(_check("deep-board-delivered", _place("deep-board", "blue-target")),
              _check("cover-restored", _place("cover", "bin_0_1", -.13, .095, .034, position=.055)), _home(),
              milestones=(_check("cover-staged", _place("cover", "red-stage")),
                          _check("deep-board-observed", _rule("near", "robot-1", reference="w:deep-board", distanceM=1.20),
                                 _rule("visible", "deep-board", robot="w:robot-1")),
                          _check("board-delivered-before-cover", _place("deep-board", "blue-target"))),
              protect=(*_unchanged("seal", "red-stage", "blue-target"), _avoid("seal", "robot-1", "cover", "deep-board"),
                       _check("board-waits-for-sight", _forbid("deep-board"), until=2),
                       _check("cover-stays-staged", _forbid("cover"), after=1, until=3))),
        start=(.10, -1.56, pi / 2), tables=(_at("inspection", "test-wide-table", -1.86, -1.39),),
    ),
    "test-lab-rack-sliding-load": RobotTest(
        _task("滑载纸盒换端与定向交付",
              "持盒将金属件移到无标记的一端。",
              "纸盒平放到黑色接料盘，橙标端朝向桌上的蓝色标记，金属件保持在无标端。",
              _RETURN_HOME,
              constraints=("只抓取纸盒，金属件全程留在纸盒里。",)),
        (*_lab_stock("slide"), *_lab_carton_stock(),
         _on("receiving-tray", "lab-rack-receiving_tray", 0, 0, support="inspection"),
         _marker("blue", "inspection", 0, -.41)),
        _goal(_check("carton-directed", _place("transfer_carton", "receiving-tray", y=.110, height=.049,
                                                position=.055, rotation=_FLAT_CARTON, up=0)),
              _check("load-kept-at-unmarked-end", _CASE_FAR_END), _home(),
              milestones=(_check("carton-lifted", _held("transfer_carton")),
                          _check("load-shifted-while-held", _held("transfer_carton"), _CASE_FAR_END)),
              protect=(*_unchanged("rack", "receiving-tray", "marker-blue"),
                       _check("never-grasp-load", _forbid("transfer_payload")),
                       _check("load-contained", _rule("within", "transfer_payload", container="w:transfer_carton",
                                                      bounds=[[-.073, .073], [-.035, .035], [-.01, .22]])))),
        start=(.13, -1.53, pi / 2), tables=(_at("inspection", "test-wide-table", -1.86, -1.39),), revision=5,
    ),
}
