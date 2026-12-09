from   __future__ import annotations
from   pathlib    import Path
from   typing     import Annotated, Any, Self
import json
import warnings

from pydantic import Field, TypeAdapter, field_validator

from cl.app.model import FrozenBaseModel

class BaseConfig(FrozenBaseModel):
    """ Base configuration for a BNN Game. """
    env_config: dict[str, Any]
    """ Configurations for the GridworldCollectFoodEnv. """
    env_version: Annotated[str | None, Field(json_schema_extra={"required": False})] = None
    """(Optional, unused) Retained for compatibility with existing configurations."""
    stop_after_seconds: float | None = None
    """ Number of seconds. """
    show_render: bool = False
    """ Show the frame render (local use only). """

    @field_validator("env_version")
    @classmethod
    def warn_unused_env_version(cls, value: str | None) -> str | None:
        """Warn when an unused environment version is supplied."""
        if value is not None:
            warnings.warn(
                "env_version is unused; GridworldCollectFoodEnv is always used.",
                UserWarning,
                stacklevel=2,
            )
        return value

    @classmethod
    def from_dict(cls, obj: dict) -> Self:
        """ Loads an instance of configuration from a Python dict. """
        return TypeAdapter(cls).validate_python(obj, extra="forbid")

    @classmethod
    def from_file(cls, fpath: Path | str) -> Self:
        """ Loads an instance of configuration from a save file.

        Args:
            fpath: path to the file to load.
        """
        if isinstance(fpath, str):
            fpath = Path(fpath)

        def with_int_key(dct: dict) -> dict:
            """ Parses potentially integer dict keys. """
            return {
                int(k) if isinstance(k, str) and k.lstrip('-').isdigit() else k : v
                for k, v in dct.items()
                }

        with open(fpath, "r") as f:
            data = json.load(f, object_hook=with_int_key)

        return cls.from_dict(data)

    def save(self, fpath: Path | str):
        """ Saves the AnalysisResult a json file.

        Args:
            fpath: save path.
        """
        if isinstance(fpath, str):
            fpath = Path(fpath)

        data = self.model_dump()
        fpath.parent.mkdir(parents=True, exist_ok=True)
        with open(fpath, "w") as f:
            json.dump(data, f, indent=4)
