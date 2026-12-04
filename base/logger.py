import os
import logging
from pathlib import Path

def setup_logger(log_file_path="logs/app.log"):
    """
    创建日志实例对象。
    :param log_file_path: 日志文件路径。默认是logs/app.log
    :return: 日志类实例对象。后续拿着直接用
    """

    real_file_path = Path(__file__).parent.parent / log_file_path

    """
        os.makedirs：创建目录
        os.path.dirname：获得目录名称
        exist_ok=True：如果目录不存在就创建；存在的话，啥都不干
    """
    os.makedirs(name=os.path.dirname(real_file_path),exist_ok=True)

    logger = logging.getLogger("EduRAG")
    logger.setLevel(logging.INFO)

    console_config = logging.StreamHandler()

    file_config = logging.FileHandler(
        filename=real_file_path,
        mode="a",
        encoding="UTF-8"
    )

    formatter = logging.Formatter(fmt="%(asctime)s - %(levelname)s - %(module)s %(lineno)d - %(message)s")

    console_config.setFormatter(formatter)
    file_config.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(file_config)
        logger.addHandler(console_config)

    return logger


logger = setup_logger()



