"""Start Spark on one machine, with the same settings everywhere."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from engine.data.download import fetch_file
from engine.data.java import java_home
from engine.paths import CACHE

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

# Hadoop needs winutils.exe to write files on Windows. This small Apache-licensed class writes
# through plain Java instead, so no unofficial Windows binary has to be installed.
_LOCAL_FS = "hadoop-bare-naked-local-fs-0.1.0.jar"
_LOCAL_FS_URL = (
    f"https://repo1.maven.org/maven2/com/globalmentor/hadoop-bare-naked-local-fs/0.1.0/{_LOCAL_FS}"
)
_LOCAL_FS_SHA256 = "e0cc30fb0531eb0b59468dc0abf5b257533d2365b5e9f45e795edd707aa78c62"


def spark_session(
    app: str, *, cores: int | None = None, memory: str | None = None, ui: bool = False
) -> SparkSession:
    """Four cores and 2 GB by default. Set ENGINE_SPARK_CORES and ENGINE_SPARK_MEMORY to change."""
    import pyspark
    from pyspark.sql import SparkSession

    os.environ["JAVA_HOME"] = str(java_home())
    os.environ["SPARK_HOME"] = str(Path(pyspark.__file__).parent)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    cores = cores or int(os.environ.get("ENGINE_SPARK_CORES", 4))
    memory = memory or os.environ.get("ENGINE_SPARK_MEMORY", "2g")
    scratch = CACHE / "spark"
    scratch.mkdir(parents=True, exist_ok=True)
    builder = (
        SparkSession.builder.appName(app)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", memory)
        .config("spark.driver.extraJavaOptions", "-XX:+UseSerialGC")  # the smallest footprint
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.local.dir", str(scratch))
        .config("spark.sql.warehouse.dir", str(scratch / "warehouse"))
        .config("spark.sql.shuffle.partitions", 32)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", str(ui).lower())
        .config("spark.ui.showConsoleProgress", "false")
    )
    if platform.system() == "Windows":
        jar = fetch_file(_LOCAL_FS_URL, CACHE / "jars" / _LOCAL_FS, _LOCAL_FS_SHA256)
        builder = builder.config("spark.driver.extraClassPath", str(jar)).config(
            "spark.hadoop.fs.file.impl", "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem"
        )
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    return session
