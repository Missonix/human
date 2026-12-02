"""Recognize explicit first-person claims that can lock a schedule block."""

from collections.abc import Iterator
from dataclasses import dataclass
from re import Pattern, compile
from typing import Literal
from unicodedata import normalize

from human.promises.dates import DATE_PHRASE, DAY_PERIODS

type StateKind = Literal["location", "activity"]

_PLACES = (
    r"图书馆|食堂|宿舍楼|宿舍|寝室|家里|家|教室|教学楼|实验楼|办公楼|自习室|实验室"
    r"|操场|体育馆|健身房|篮球场|足球场|游泳馆|校门口|校园|学校"
    r"|书店|书屋|咖啡店|奶茶店|便利店|小卖部|超市|商场|菜市场|市场|饭馆|餐厅|公园"
    r"|车站|地铁站|火车站|公交站|机场|医院|药店|办公室|公司|小区|快递站"
)
_ACTIVITIES = (
    r"吃饭|休息|复习|学习|看书|写作业|上课|看电影|逛街|跑步|散步|洗澡"
    r"|刷手机|听歌|打游戏|背单词|打球|午睡|睡觉|考试|看视频|收拾东西|做饭|买菜|自习|写论文|做题"
    r"|吃早饭|吃午饭|吃晚饭|喝奶茶|喝咖啡|写代码|写实验报告|写读书报告|写实习报告|写笔记"
    r"|整理明信片|整理邮票|整理笔记|整理房间|收拾房间|画画|练琴|追剧|锻炼|健身|加班|开会|上班|值班|理货"
    r"|写周报|整理纸张|整理小票|读小说|整理老照片"
)
_SENTENCE = compile(r"([^。！？\n.!?]+)([。！？.!?]*)")
_CLAUSE = compile(r"[^，、；,;]+")
_QUOTED = compile(r'“[^”]*(?:”|$)|‘[^’]*(?:’|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|"[^"]*(?:"|$)')
_IF = r"如果|假如|假设|假使|设若|万一|要是|倘若"
_CONDITIONAL = compile(
    rf"{_IF}|(?<![仿宛自倘])若(?!(?:干|无其事))"
    r"|一旦|即使|即便|哪怕|但凡|凡是|的话(?:$|[就那我你他她则便]|一起|可以|也可以|来|过来)"
)
_CONNECTIVE = r"(?:但是|但|不过|可是|只是说|只是|就是|而且)"
_RETROACTIVE_CONDITION = compile(
    r"除非|前提是|只要"
    rf"|^{_CONNECTIVE}?我?(?:还(?:要|得)?|要|得|也)?(?:看情况|看天气|不一定)"
    r"|^(?:计划|行程|时间|地点)?(?:还|暂)?待定"
)
_OTHERWISE = compile(r"要?不然|否则")
_PEER = r"(?:你们?|您)"
_PEER_CONDITION_BODY = r"[^我你他她您]+?"
_INVITATION = r"(?:过来|来|一起|跟我一起)(?:[^我你他她您]*|找我[吧呀啊啦哦]?)"
_INVITATION_LEAD = r"(?:(?:也)?可以|就)"
_PEER_INVITATION = compile(
    rf"(?:{_IF}|若)?{_PEER}{_PEER_CONDITION_BODY}"
    rf"(?:的话{_INVITATION_LEAD}?|{_INVITATION_LEAD})(?P<invitation>{_INVITATION})"
)
_PEER_CONDITION = compile(
    rf"(?:(?:{_IF}|若){_PEER}|{_PEER}若){_PEER_CONDITION_BODY}"
    rf"|{_PEER}{_PEER_CONDITION_BODY}的话"
)
_INVITATION_CLAUSE = compile(rf"{_PEER}?{_INVITATION_LEAD}?{_INVITATION}")
_PEER_ALTERNATIVE = compile(
    rf"(?:{_OTHERWISE.pattern}|没空){_PEER}{_INVITATION_LEAD}?"
    r"(?:下次|改天|晚点|明天|后天|有空时)?(?:再)?(?:一起)?(?:过来|来)(?:找我)?[吧呀啊啦哦]?"
)
_QUESTION = compile(
    r"是不是|还是|是否|(?:在|到|去|回)哪|哪(?:里|儿|个|位|家|间|栋|层|座|边|所|种|天|些|一)|"
    r"怎么|为什么|什么|(?:^|[你我他她])哪$|^[你我他她]们?呢$"
)
CLEFT_PREDICATE = compile(
    r"的(?:人|那个人|家伙)?"
    r"(?P<modifiers>(?:就|才|并|却|可|也|都|还|正|只|其实|本来|应该|大概|可能|压根|根本)*)"
    r"(?P<copula>不是|是)"
)
_OTHER_QUESTION = compile(r"^[你他她]")
_FLOOR = r"[0-9０-９一二三四五六七八九十]+楼"
_BUILDING_TYPE = r"教学楼|宿舍楼|实验楼|办公楼|楼|栋|座"
_NUMBERED_BUILDING = rf"[0-9０-９一二三四五六七八九十]{{1,3}}号(?:{_BUILDING_TYPE})"
_PLACE_DEMONSTRATIVE = r"[这那][家个间座所栋]"
_ACTION_HEAD = (
    r"整理|准备|收拾|打印|复印|复查|检查|做|写|读|看|听|画|学|练|跑|走|骑|游|散步|"
    r"玩|打|踢|唱|跳|剪|录|背|洗|刷|修|包|煮|买|卖|挑|逛|吃|喝|睡|休息|考试|上课|自习|复习"
    r"|找|寻|查|搜|问|订|盯|想|聊|谈|说|讲|骂|夸|怕|躲|逃|选|约|催|叫|联系"
    r"|打听|咨询|关注|翻|填|投|寄|改|删|存|发|拍"
)
_STARTS_ACTION = compile(rf"{_ACTION_HEAD}|送|接|等|办|回|到|来|赶|冲|进|出|往|陪")
_NOW = r"现在|此刻|这会儿"
_STATE_TIME = rf"{_NOW}|刚刚?|已经"
_EXPLICIT_SELF = compile(rf"(?:{_STATE_TIME})?我")
_EXPLICIT_RESUMPTION = compile(rf"(?:{DATE_PHRASE})?{_EXPLICIT_SELF.pattern}")
_RECENT = compile(r"刚刚?|已经")
_RETURN_TO_NOW = compile(rf"(?:我?(?:{_NOW})|我?(?:刚刚?到|已经在))")
_CALENDAR_NUMBER = r"(?:\d{1,2}|[零〇一二三四五六七八九十]{1,3})"
_CLOCK_NUMBER = rf"(?:{_CALENDAR_NUMBER}|两)"
_CLOCK_TIME = rf"(?:\d{{1,2}}[:：]\d{{2}}|{_CLOCK_NUMBER}点(?:半|{_CLOCK_NUMBER}分)?)"
_DAY_PERIOD_SUFFIX = rf"(?:{'|'.join(DAY_PERIODS)})?"
_NON_CURRENT = (
    rf"(?:{_CALENDAR_NUMBER}月)?{_CALENDAR_NUMBER}[日号]"
    rf"(?!(?:{_BUILDING_TYPE}|[室层排路街巷院区线])){_DAY_PERIOD_SUFFIX}"
    r"|今晚|(?:大前天|前天|昨天|昨晚|昨早|昨儿|明天|明早|明晚|明儿|后天|大后天|后早|后晚"
    r"|(?:上|下|这|本)?(?:周末|(?:周|星期|礼拜)[一二三四五六日天1-7１-７])"
    r"|上周|下周|上星期|下星期|上个月|下个月|去年|明年"
    r"|待会儿?|等会儿?|等下|一会儿?|过会儿?|稍后|回头"
    r"|之前|以前|以后|之后|当时|那天|那会儿|前几天|过几天)"
    rf"{_DAY_PERIOD_SUFFIX}"
)
_PRE_PREDICATE_TIME = (
    rf"(?:{_NON_CURRENT}|今天{_DAY_PERIOD_SUFFIX}|到时候)?"
    rf"(?:{_CLOCK_TIME}(?:以前|以后|之前|之后|左右|前后|起|多)?)?(?:{_STATE_TIME})?"
)
_UNCERTAINTY = r"可能|也许|大概|不一定|说不定|未必"
_UNCERTAIN = compile(
    rf"^{_CONNECTIVE}?(?:我{_PRE_PREDICATE_TIME}|{_PRE_PREDICATE_TIME}我?)"
    rf"(?:{_UNCERTAINTY})"
)
_RETROSPECTIVE_LIMIT = compile(
    r"看情况|看天气(?!预报)|待定|不一定|要不.*不去|算了|取消"
    rf"|(?:我{_PRE_PREDICATE_TIME}(?:也|就|还是)?|就|^{_CONNECTIVE}{_PRE_PREDICATE_TIME})"
    r"不(?:去|回|来)"
)
_PLAN_RETRACTION_DATE = rf"(?:{DATE_PHRASE}|{_NON_CURRENT})"
_PLAN_RETRACTION_TERMS = rf"(?:{_UNCERTAINTY}|算了|取消|作罢|改[天日期](?:再)?|不打算|不准备|不再|不想|不能|不会|不|没法|没有|没|无法)"
_RETRACTION_OPENING = (
    rf"{_CONNECTIVE}?(?P<leading_self>我们?)?"
    rf"(?:(?P<when>{_PLAN_RETRACTION_DATE})(?P<dated_self>我们?)?"
    rf"(?:\(?(?P<alias>{DATE_PHRASE})\)?(?P<alias_self>我们?)?)?)?"
)
_PLAN_RETRACTION = compile(
    _RETRACTION_OPENING + rf"{_PRE_PREDICATE_TIME}(?:还是|再也|也|就|临时)?"
    rf"{_PLAN_RETRACTION_TERMS}+(?P<action>.*)"
)
_ARRIVAL = r"(?:回到|返回|前往|去|回|到)"
_NARRATIVE_HEAD = compile(
    rf"(?:{_STATE_TIME})?(?:正在|正|还|就|才|要|想|没|不)*"
    rf"(?:在|待在|{_ARRIVAL}|有空|有事|很|取|{_ACTION_HEAD})"
)
_SELF_RETRACTION_CONTEXT = compile(
    _RETRACTION_OPENING
    + rf"(?:打算|计划|决定|准备|要|想|会|得|先|再|也)*{_PRE_PREDICATE_TIME}{_NARRATIVE_HEAD.pattern}"
)
# A date prefix sets the scope on its own. Consume known time details for subject tracking.
_DATED_CLAUSE = compile(
    rf"(?P<self>我)?(?:{_NON_CURRENT})(?:{_CLOCK_TIME})?"
    r"(?:以前|以后|之前|之后|左右|前后|起|多)?(?:过一?小?会儿?)?(?:的时候|时)?"
)
_LOCATION_OPENING = (
    rf"(?P<prefix>(?:{_STATE_TIME})?我?(?:{_STATE_TIME})?)(?:还|就|正)?"
    r"(?P<verb>待在|到了?|回到了?|回|在)"
)
_PROGRESS_OPENING = rf"(?:{_STATE_TIME})?我?(?:{_STATE_TIME})?(?:正在|在)"
_STATE_PARTICLE = r"(?:了|呢|呀|啊|啦)"
_KNOWN_PLACES = rf"(?:{_PLACES}|{_NUMBERED_BUILDING})(?:{_FLOOR}|门口)?"
_KNOWN_PLACE_VALUE = compile(_KNOWN_PLACES)
_QUALIFIED_NARRATIVE_OBJECT = compile(
    r"[^的]+(?:附近|旁边|对面|隔壁|周边)的(?P<place_tail>[^的]+)"
    r"|[^的]+(?:了|过)[我你他她您]们?的(?:笔记|作业|课表|资料|书包|充电器)"
)
_PERSON_RELATIVE = compile(
    r".+的[那这]?[个位名帮群]?"
    r"(?:同学|室友|舍友|朋友|闺蜜|同事|老师|家人|爸妈|父母|爸爸|妈妈|爸|妈|哥|姐|弟|妹|"
    r"学长|学姐|学弟|学妹|班长|老板|医生|邻居|亲戚|男生|女生|人)"
)
_SELF_POSSESSIVE_OBJECT = compile(r".+我们?的.+")
_KNOWN_ACTIVITY_VALUE = compile(_ACTIVITIES)
_LOCATION = compile(
    _LOCATION_OPENING + rf"(?P<place>{_KNOWN_PLACES})"
    rf"(?P<suffix>{_STATE_PARTICLE}|(?P<activity>{_ACTIVITIES}){_STATE_PARTICLE}?|"
    rf"(?:{_ACTION_HEAD}|陪).+)?"
)
_ACTIVITY = compile(
    rf"(?:{_PROGRESS_OPENING}|我(?:{_STATE_TIME})?)(?P<activity>.+?){_STATE_PARTICLE}?"
)
_QUALIFIED_LOCATION = compile(
    _LOCATION_OPENING
    + rf"(?:(?!(?:{_STARTS_ACTION.pattern}|{_KNOWN_PLACES}))[\w\-·])*{_PLACE_DEMONSTRATIVE}"
    + rf"(?P<place>{_KNOWN_PLACES})(?P<suffix>{_STATE_PARTICLE})?"
)
_ARRIVAL_PREFIX = compile(_ARRIVAL)
_DESTINATION_PREFIX = compile(rf"{_ARRIVAL}|在")
_PURPOSE = compile(
    rf"(?P<adverbs>(?:顺便|顺路|然后|再|先|一起|一块|顺手)*)"
    rf"(?:{_STARTS_ACTION.pattern}|上班|下班|上网|下棋|开会|健身|锻炼|"
    r"去|见|参加|预约|参观|考察)"
)
_INTERNAL_LOCATIVE = compile(r"里面?|内|中")
_EXTERNAL_LOCATIVE = compile(
    r"(?:外面?|旁(?:边)?|门口|附近|对面|楼[上下]|前|后|处|那儿?|这儿?)(?:的)?"
)
_PLACE_NOUN_END = compile(
    r"(?:[馆院园店站区室厅楼栋校门场街路桥山湖寺庙塔宫堂城港社局所吧坊阁屋舍庄湾岛]|中心|门口)$"
)
_SERVICE_FACILITY = compile(
    r"(?:打印|复印|理发|干洗|修车|洗车|自习|教学|游泳|健身|维修|休息|阅览)(?:[店馆室房楼厅场站院园]|中心)"
)
_PRIVATE_DESTINATION = compile(
    r"的|病历|体检报告|工资单|遗嘱|住址|身份证|私宅"
    r"|^(?:[你他她]|我?(?:室友|舍友|同学|同事|朋友|闺蜜|老师|爸妈|父母|妈妈|爸爸))"
)


@dataclass(frozen=True, slots=True)
class OwnStateAnchor:
    kind: StateKind
    value: str
    verb: str


@dataclass(frozen=True, slots=True)
class _ClauseSource:
    text: str
    positions: tuple[int, ...]
    index: int


type ClausePosition = tuple[int, int]


def _sentence_sources(text: str) -> Iterator[tuple[tuple[_ClauseSource, ...], str]]:
    # Mask quoted text with sentence breaks without shifting any character positions.
    unquoted = _QUOTED.sub(lambda match: "。" * len(match[0]), text)
    for sentence in _SENTENCE.finditer(unquoted):
        clauses: list[_ClauseSource] = []
        for match in _CLAUSE.finditer(sentence[1]):
            offset = sentence.start(1) + match.start()
            positions = tuple(
                index for index, char in enumerate(match[0], offset) if not char.isspace()
            )
            if positions:
                clauses.append(
                    _ClauseSource(
                        "".join(text[index] for index in positions), positions, len(clauses)
                    )
                )
        yield tuple(clauses), sentence[2]


def message_sentence_clauses(text: str) -> Iterator[tuple[tuple[str, ...], str]]:
    """Yield the normalized clauses and closing punctuation of every unquoted sentence."""
    for clauses, punctuation in _sentence_sources(text):
        yield tuple(clause.text for clause in clauses), punctuation


def _peer_invitation_indices(clauses: tuple[str, ...]) -> set[int] | None:
    """Locate peer invitation clauses after ruling out conditions on the speaker's plans."""
    invitations: set[int] = set()
    for index, clause in enumerate(clauses):
        if _UNCERTAIN.match(clause) or _RETROSPECTIVE_LIMIT.search(clause):
            return None
        if _PEER_ALTERNATIVE.fullmatch(clause):
            invitations.add(index)
            continue
        if _OTHERWISE.search(clause):
            return None
        if not _CONDITIONAL.search(clause):
            continue
        invitation = _PEER_INVITATION.fullmatch(clause)
        if invitation is not None and not _CONDITIONAL.search(invitation["invitation"]):
            invitations.add(index)
            continue
        if (
            _PEER_CONDITION.fullmatch(clause)
            and index + 1 < len(clauses)
            and _INVITATION_CLAUSE.fullmatch(clauses[index + 1])
        ):
            invitations.update((index, index + 1))
            continue
        return None
    return invitations


def _asserted_group(
    sentence_index: int, clauses: tuple[_ClauseSource, ...], punctuation: str
) -> Iterator[tuple[int, tuple[_ClauseSource, ...], bool]]:
    if any(_UNCERTAIN.match(source.text) or source.text.startswith("还是") for source in clauses):
        yield sentence_index, (), False
        return
    for index, source in enumerate(clauses):
        clause = source.text
        if (
            _QUESTION.search(clause)
            or clause.endswith(("吗", "么"))
            or (clause.endswith("呢") and not clause.startswith("我"))
            or (index == len(clauses) - 1 and any(mark in punctuation for mark in "?？"))
        ):
            if _OTHER_QUESTION.match(clause):
                yield sentence_index, clauses[:index], True
            yield sentence_index, (), False
            return
    yield sentence_index, clauses, False


def _asserted_sentences(
    text: str, *, skipped: frozenset[ClausePosition] = frozenset()
) -> Iterator[tuple[int, tuple[_ClauseSource, ...], bool]]:
    """Yield sentence clauses and whether a peer question requires an explicit subject."""
    for sentence_index, (sources, punctuation) in enumerate(_sentence_sources(text)):
        sources = tuple(
            source for source in sources if (sentence_index, source.index) not in skipped
        )
        clauses = tuple(source.text for source in sources)
        if any(_RETROACTIVE_CONDITION.search(clause) for clause in clauses):
            yield sentence_index, (), False
            continue
        condition_at = next(
            (index for index, clause in enumerate(clauses) if _CONDITIONAL.search(clause)),
            len(clauses),
        )
        if condition_at == len(clauses):
            yield from _asserted_group(sentence_index, sources, punctuation)
            continue
        tail = clauses[condition_at:]
        tail_sources = sources[condition_at:]
        invitations = _peer_invitation_indices(tail)
        if invitations is None:
            yield sentence_index, (), False
            continue
        if condition_at:
            yield from _asserted_group(sentence_index, sources[:condition_at], "")
        yield sentence_index, (), False
        group_start = None
        for index, clause in enumerate(tail):
            if index in invitations:
                if group_start is None:
                    continue
                yield from _asserted_group(sentence_index, tail_sources[group_start:index], "")
                yield sentence_index, (), False
                group_start = None
            elif group_start is None and _EXPLICIT_RESUMPTION.match(clause):
                group_start = index
        if group_start is not None:
            yield from _asserted_group(sentence_index, tail_sources[group_start:], punctuation)


def asserted_clauses_with_position(
    text: str, *, skipped: frozenset[ClausePosition] = frozenset()
) -> Iterator[tuple[tuple[ClausePosition, str], ...]]:
    """Yield asserted groups with original sentence and clause positions."""
    for sentence_index, clauses, explicit_only in _asserted_sentences(text, skipped=skipped):
        yield tuple(
            ((sentence_index, source.index), source.text)
            for source in clauses
            if not explicit_only or _EXPLICIT_SELF.match(source.text)
        )


def asserted_clauses(text: str) -> Iterator[tuple[str, ...]]:
    """Yield assertions, retaining an explicit self-statement before a peer question."""
    for clauses in asserted_clauses_with_position(text):
        yield tuple(clause for _, clause in clauses)


def _is_activity(value: str) -> bool:
    return _KNOWN_ACTIVITY_VALUE.fullmatch(value) is not None


def plan_retractions(text: str) -> Iterator[tuple[ClausePosition, str | None, str | None, str]]:
    """Yield unquoted withdrawals with their position, date and alias, and predicate."""
    for index, (clauses, punctuation) in enumerate(message_sentence_clauses(text)):
        own_subject = True
        for position, clause in enumerate(clauses):
            if (
                clause.endswith(("吗", "么"))
                or _QUESTION.search(clause)
                or _CONDITIONAL.search(clause)
                or _PERSON_RELATIVE.fullmatch(clause)
                or (position == len(clauses) - 1 and any(mark in punctuation for mark in "?？"))
            ):
                own_subject = False
                continue
            words = normalize("NFKC", clause)
            retraction = _PLAN_RETRACTION.fullmatch(words)
            context = retraction or _SELF_RETRACTION_CONTEXT.match(words)
            explicit_self = context is not None and bool(
                context["leading_self"] or context["dated_self"] or context["alias_self"]
            )
            own_subject = explicit_self or (context is not None and own_subject)
            if retraction is not None and own_subject:
                yield (
                    (index, position),
                    retraction["when"],
                    retraction["alias"],
                    retraction["action"],
                )


def _is_place_noun(value: str) -> bool:
    return bool(
        _KNOWN_PLACE_VALUE.fullmatch(value)
        or _SERVICE_FACILITY.fullmatch(value)
        or (
            _PLACE_NOUN_END.search(value)
            and not _DESTINATION_PREFIX.match(value)
            and not _PURPOSE.match(value)
        )
    )


def _starts_purpose(value: str) -> bool:
    particle = _INTERNAL_LOCATIVE.match(value) or _EXTERNAL_LOCATIVE.match(value)
    if particle is None:
        return _PURPOSE.match(value) is not None and not _is_place_noun(value)
    remainder = value[particle.end() :]
    purpose = _PURPOSE.match(remainder)
    return purpose is not None and not any(
        _is_place_noun(remainder[:end])
        for end in range(purpose.end("adverbs") + 1, len(remainder) + 1)
    )


def _is_destination_noun(value: str) -> bool:
    return _is_place_noun(value) and not any(
        _is_place_noun(value[:end]) and _starts_purpose(value[end:]) for end in range(1, len(value))
    )


def _landmark_tails(target: str) -> Iterator[str]:
    for end in range(1, len(target)):
        particle = _EXTERNAL_LOCATIVE.match(target, end) or _INTERNAL_LOCATIVE.match(target, end)
        if particle is not None and _is_destination_noun(target[:end]):
            yield target[particle.end() :]


def _destination_suffix(target: str, place: str) -> str | None:
    """Return what follows the stated destination, which may follow a landmark."""
    if target.startswith(place):
        return target[len(place) :]
    return next(
        (tail[len(place) :] for tail in _landmark_tails(target) if tail.startswith(place)), None
    )


def _is_destination(place: str, suffix: str) -> bool:
    return (
        not suffix or (_EXTERNAL_LOCATIVE.match(suffix) is None and _starts_purpose(suffix))
    ) and _is_destination_noun(place)


def matches_destination(action: str, place: str) -> bool:
    """Match a locative predicate whose full destination supports the hint."""
    prefix = _DESTINATION_PREFIX.match(action)
    if prefix is None or not place.isalnum() or _PRIVATE_DESTINATION.search(place):
        return False
    target = action[prefix.end() :]
    if place in ("家", "家里"):
        place = "家里" if target.startswith("家里") else "家"
    suffix = _destination_suffix(target, place)
    return suffix is not None and _is_destination(place, suffix)


def movement_destination(action: str) -> str | None:
    """Extract an arrival destination without its reference landmark or purpose."""
    arrival = _ARRIVAL_PREFIX.match(action)
    if arrival is None:
        return None
    target = action[arrival.end() :]
    for tail in (*_landmark_tails(target), target):
        for end in range(1, len(tail) + 1):
            place = tail[:end]
            if not _PRIVATE_DESTINATION.search(place) and _is_destination(place, tail[end:]):
                return "家" if place == "家里" else place
    return None


def matches_destination_prefix(predicate: str, core: str) -> bool:
    """Allow shortening an arrival followed by a purpose clause."""
    arrival = _ARRIVAL_PREFIX.match(core)
    predicate_arrival = _ARRIVAL_PREFIX.match(predicate)
    return bool(
        arrival
        and predicate_arrival
        and arrival[0] == predicate_arrival[0]
        and matches_destination(predicate, core[arrival.end() :])
    )


def advances_own_subject(
    predicate: str,
    own_subject: bool,
    *,
    explicit_self: bool = False,
    narrative_head: Pattern[str] = _NARRATIVE_HEAD,
) -> bool:
    """Advance the speaker across a complete narrative or an implied-subject action."""
    if (
        not (own_subject or explicit_self)
        or narrative_head.match(predicate) is None
        or _PERSON_RELATIVE.fullmatch(predicate)
    ):
        return False
    if "的" not in predicate or _SELF_POSSESSIVE_OBJECT.fullmatch(predicate):
        return True
    qualified_object = _QUALIFIED_NARRATIVE_OBJECT.fullmatch(predicate)
    if qualified_object is None:
        return False
    place_tail = qualified_object["place_tail"]
    return (
        place_tail is None
        or _is_destination_noun(place_tail)
        or any(
            _is_destination_noun(place_tail[:end]) and _starts_purpose(place_tail[end:])
            for end in range(1, len(place_tail))
        )
    )


def message_anchor_spans(text: str) -> tuple[tuple[OwnStateAnchor, int, int], ...]:
    """Return present or just-completed claims with half-open original character spans."""
    anchors = []
    own_subject = True
    for _, clauses, explicit_only in _asserted_sentences(text):
        if not clauses:
            own_subject = False
        current = True
        for source in clauses:
            clause = source.text
            if _PERSON_RELATIVE.fullmatch(clause):
                own_subject = False
                continue
            dated = _DATED_CLAUSE.match(clause)
            if _RETURN_TO_NOW.match(clause):
                current = True
            elif dated:
                current = False
            if CLEFT_PREDICATE.search(clause):
                own_subject = False
                continue
            if not current:
                subject_clause = (
                    (dated["self"] or "") + clause[dated.end() :] if dated is not None else clause
                )
                if subject_clause:
                    subject_prefix = _EXPLICIT_SELF.match(subject_clause)
                    subject_end = subject_prefix.end() if subject_prefix else 0
                    own_subject = advances_own_subject(
                        subject_clause[subject_end:],
                        own_subject and dated is None,
                        explicit_self=subject_prefix is not None,
                    )
                continue
            subject_prefix = _EXPLICIT_SELF.match(clause)
            if (explicit_only or not own_subject) and not subject_prefix:
                continue
            anchor = None
            activity = None
            end = 0
            if match := _LOCATION.fullmatch(clause) or _QUALIFIED_LOCATION.fullmatch(clause):
                verb, place, suffix = match["verb"], match["place"], match["suffix"]
                activity = match.groupdict().get("activity")
                end = match.end("place")
                if verb in ("待在", "在"):
                    anchor = OwnStateAnchor("location", place, "在")
                else:
                    arrived = _RECENT.search(match["prefix"]) is not None or verb.endswith("了")
                    if arrived or suffix in ("了", "啦"):
                        anchor = OwnStateAnchor(
                            "location", place, "回" if verb.startswith("回") else "到"
                        )
                        if not arrived:
                            end = match.end("suffix")
            elif (match := _ACTIVITY.fullmatch(clause)) and _is_activity(match["activity"]):
                anchor = OwnStateAnchor("activity", match["activity"], "")
                end = match.end("activity")
            own_subject = anchor is not None or advances_own_subject(
                clause[subject_prefix.end() :] if subject_prefix else clause,
                own_subject,
                explicit_self=subject_prefix is not None,
            )
            if anchor is not None:
                start = source.positions[0]
                anchors.append((anchor, start, source.positions[end - 1] + 1))
                if activity is not None and match is not None:
                    anchors.append(
                        (
                            OwnStateAnchor("activity", activity, ""),
                            start,
                            source.positions[match.end("activity") - 1] + 1,
                        )
                    )
    return tuple(anchors)


def message_anchors(text: str) -> tuple[OwnStateAnchor, ...]:
    """Extract unique present or just-completed claims in their source order."""
    return tuple(dict.fromkeys(anchor for anchor, _, _ in message_anchor_spans(text)))
