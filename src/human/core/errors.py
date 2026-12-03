class HumanError(Exception):
    default_message = "操作失败。请检查配置和数据库状态。"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(self.default_message if message is None else message)


class ConfigError(HumanError):
    default_message = "配置无效。请检查配置文件和对应环境的变量。"


class EmbeddingFailure(HumanError):
    default_message = "嵌入推理暂时失败。"


class DatabaseUnavailable(HumanError):
    default_message = "无法连接数据库。请先运行 make db-up，再检查连接配置。"


class MigrationError(HumanError):
    default_message = "数据库迁移失败。请检查迁移文件及已执行的迁移记录。"


class StartupRefused(HumanError):
    default_message = "启动校验失败。请检查配置与数据库的环境标记。"


class EnvironmentMismatch(StartupRefused):
    default_message = "数据库环境与配置不一致。请选择匹配的配置和数据库。"


class ClockMismatch(StartupRefused):
    default_message = "数据库时钟与配置不一致。请选择时钟模式匹配的数据库。"


class QQCredentialMismatch(StartupRefused):
    default_message = "QQ 凭证环境标记缺失或不匹配。请使用当前环境对应的凭证目录。"


class DatabaseNotInitialized(StartupRefused):
    default_message = "数据库尚未初始化。请人工核对同名库及其身份记录。"


class SuperuserNotAllowed(StartupRefused):
    default_message = "超级用户可以绕过环境隔离。请改用当前环境的普通数据库账号。"


class LLMFailure(HumanError):
    default_message = "模型调用失败。"


class BudgetExceeded(LLMFailure):
    default_message = "本次模型调用将超过预算硬上限。"


class CircuitOpen(LLMFailure):
    default_message = "模型网关处于熔断冷却期。"


class DeadlineExceeded(LLMFailure):
    default_message = "模型调用超过截止时间。"


class LLMAuthError(LLMFailure):
    default_message = "模型网关认证失败。请检查 OPENDESIGN_API_KEY。"


class LLMUnavailable(LLMFailure):
    default_message = "模型调用的所有尝试均失败。"


class CassetteMiss(LLMFailure):
    default_message = "回放文件中没有此模型请求的录制记录。"


class CassetteUnfaithful(CassetteMiss):
    default_message = "这条录制的回复里有已脱敏的图片引用，无法保真回放。"


class LifeProgressChanged(StartupRefused):
    default_message = "另一个实例刚运行过，请重新启动。"
