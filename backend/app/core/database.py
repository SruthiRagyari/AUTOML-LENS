"""Database setup using SQLAlchemy (PostgreSQL in production, SQLite locally)."""
import logging
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings

logger = logging.getLogger(__name__)
Base = declarative_base()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(320), nullable=False, unique=True, index=True)
    password_hash = Column(String(512), nullable=False)
    display_name = Column(String(120), nullable=False, default="")
    is_admin = Column(Boolean, nullable=False, default=False)
    is_active = Column(Boolean, nullable=False, default=True)
    email_verified = Column(Boolean, nullable=False, default=False)
    email_verified_at = Column(DateTime, nullable=True)
    last_login_at = Column(DateTime, nullable=True)
    # Optional per-user quota overrides (null = use server default)
    max_file_size_mb = Column(Integer, nullable=True)
    storage_quota_mb = Column(Integer, nullable=True)
    daily_train_limit = Column(Integer, nullable=True)
    daily_chat_limit = Column(Integer, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    updated_at = Column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    sessions = relationship("UserSession", back_populates="user", cascade="all, delete-orphan")
    auth_tokens = relationship("AuthToken", back_populates="user", cascade="all, delete-orphan")
    datasets = relationship("Dataset", back_populates="owner", cascade="all, delete-orphan")
    experiments = relationship("Experiment", back_populates="owner", cascade="all, delete-orphan")
    conversations = relationship("ChatConversation", back_populates="owner", cascade="all, delete-orphan")
    usage_records = relationship("UsageRecord", back_populates="owner", cascade="all, delete-orphan")


class UserSession(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash = Column(String(128), nullable=False, unique=True, index=True)
    csrf_token = Column(String(128), nullable=False)
    user_agent = Column(String(500), nullable=True)
    ip_address = Column(String(64), nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    last_seen_at = Column(DateTime, nullable=False, default=_utcnow)
    expires_at = Column(DateTime, nullable=False, index=True)

    user = relationship("User", back_populates="sessions")


class AuthToken(Base):
    __tablename__ = "auth_tokens"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    purpose = Column(String(32), nullable=False, index=True)  # verify_email | reset_password
    token_hash = Column(String(128), nullable=False, unique=True, index=True)
    expires_at = Column(DateTime, nullable=False, index=True)
    used_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)

    user = relationship("User", back_populates="auth_tokens")


class LoginAttempt(Base):
    __tablename__ = "login_attempts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(320), nullable=False, index=True)
    ip_address = Column(String(64), nullable=False, index=True)
    succeeded = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow, index=True)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer)
    rows = Column(Integer)
    columns = Column(Integer)
    profile_json = Column(Text)
    uploaded_at = Column(DateTime, default=_utcnow)

    owner = relationship("User", back_populates="datasets")
    experiments = relationship("Experiment", back_populates="dataset", cascade="all, delete-orphan")


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    name = Column(String(255))
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    target_column = Column(String(255))
    problem_type = Column(String(50))  # classification / regression
    primary_metric = Column(String(50))
    mode = Column(String(50), default="llm_assisted")
    n_folds = Column(Integer, default=5)
    n_trials = Column(Integer, default=20)
    status = Column(String(50), default="created")
    llm_provider = Column(String(100))
    llm_analysis_json = Column(Text)
    preprocessing_json = Column(Text)
    feature_engineering_json = Column(Text)
    model_selection_json = Column(Text)
    progress_json = Column(Text)
    results_json = Column(Text)
    best_model_name = Column(String(255))
    best_score = Column(Float)
    explainability_json = Column(Text)
    report_path = Column(String(500))
    error_message = Column(Text)
    task_description = Column(Text)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    owner = relationship("User", back_populates="experiments")
    dataset = relationship("Dataset", back_populates="experiments")
    training_runs = relationship("TrainingRun", back_populates="experiment", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="experiment", cascade="all, delete-orphan")
    model_artifacts = relationship("ModelArtifact", back_populates="experiment", cascade="all, delete-orphan")
    reports = relationship("Report", back_populates="experiment", cascade="all, delete-orphan")
    training_jobs = relationship("TrainingJob", back_populates="experiment", cascade="all, delete-orphan")


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    model_name = Column(String(255), nullable=False)
    display_name = Column(String(255))
    status = Column(String(50), default="queued")
    baseline_metrics_json = Column(Text)
    optimized_metrics_json = Column(Text)
    best_params_json = Column(Text)
    cv_scores_json = Column(Text)
    optimization_history_json = Column(Text)
    optimization_json = Column(Text)
    training_time = Column(Float)
    prediction_time = Column(Float)
    error_message = Column(Text)
    model_path = Column(String(500))
    created_at = Column(DateTime, default=_utcnow)

    experiment = relationship("Experiment", back_populates="training_runs")


class ModelArtifact(Base):
    __tablename__ = "models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    model_name = Column(String(255), nullable=False)
    display_name = Column(String(255))
    model_path = Column(String(500))
    preprocessor_path = Column(String(500))
    metadata_path = Column(String(500))
    file_size = Column(Integer, default=0)
    is_best = Column(Boolean, default=False)
    primary_metric = Column(String(50))
    cv_score = Column(Float, nullable=True)
    test_score = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)

    experiment = relationship("Experiment", back_populates="model_artifacts")


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="queued", index=True)  # queued|running|done|failed
    fast_demo = Column(Boolean, nullable=False, default=False)
    seed = Column(Integer, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)

    experiment = relationship("Experiment", back_populates="training_jobs")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    prediction_type = Column(String(50))  # single / batch
    input_json = Column(Text)
    result_json = Column(Text)
    batch_file_path = Column(String(500))
    created_at = Column(DateTime, default=_utcnow)

    experiment = relationship("Experiment", back_populates="predictions")


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer, default=0)
    created_at = Column(DateTime, nullable=False, default=_utcnow)

    experiment = relationship("Experiment", back_populates="reports")


class ChatConversation(Base):
    __tablename__ = "chat_conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(160), nullable=False, default="New chat")
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True, index=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    updated_at = Column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow, index=True)

    owner = relationship("User", back_populates="conversations")
    messages = relationship("ChatMessage", back_populates="conversation", cascade="all, delete-orphan")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey("chat_conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    provider = Column(String(100), nullable=True)
    is_error = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)

    conversation = relationship("ChatConversation", back_populates="messages")


class UsageRecord(Base):
    __tablename__ = "usage_records"
    __table_args__ = (
        UniqueConstraint("owner_id", "usage_date", name="uq_usage_owner_date"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    usage_date = Column(String(10), nullable=False, index=True)  # YYYY-MM-DD (UTC)
    train_count = Column(Integer, nullable=False, default=0)
    chat_count = Column(Integer, nullable=False, default=0)
    predict_count = Column(Integer, nullable=False, default=0)
    upload_bytes = Column(Integer, nullable=False, default=0)
    updated_at = Column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    owner = relationship("User", back_populates="usage_records")


# Engine and session factory
_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        url = settings.resolved_database_url
        engine_kwargs: dict = {"echo": False, "pool_pre_ping": True}
        connect_args: dict = {}
        if url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
            engine_kwargs["poolclass"] = StaticPool
            engine_kwargs.pop("pool_pre_ping", None)
        _engine = create_engine(
            url,
            connect_args=connect_args,
            **engine_kwargs,
        )
        if url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def _enable_sqlite_fks(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()
    return _engine


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=get_engine()
        )
    return _SessionLocal


def get_db():
    """Dependency for FastAPI routes."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        try:
            db.close()
        except Exception as exc:  # pragma: no cover - best-effort teardown
            logger.warning("Database session teardown failed: %s", exc)


def _ensure_column(engine, table_name: str, column_name: str, ddl_type: str) -> None:
    cols = {c["name"] for c in inspect(engine).get_columns(table_name)}
    if column_name not in cols:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {ddl_type}"))


def init_db():
    """Create all tables and safely add new columns to legacy SQLite databases."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    try:
        table_names = set(inspect(engine).get_table_names())
        if "experiments" in table_names:
            _ensure_column(engine, "experiments", "model_selection_json", "TEXT")
            _ensure_column(engine, "experiments", "progress_json", "TEXT")
            _ensure_column(engine, "experiments", "owner_id", "INTEGER")
        if "datasets" in table_names:
            _ensure_column(engine, "datasets", "owner_id", "INTEGER")
        if "training_runs" in table_names:
            _ensure_column(engine, "training_runs", "optimization_json", "TEXT")
            _ensure_column(engine, "training_runs", "owner_id", "INTEGER")
        if "predictions" in table_names:
            _ensure_column(engine, "predictions", "owner_id", "INTEGER")
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Could not upgrade existing tables: %s", exc)
