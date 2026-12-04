"""
    工作中如何设置日志级别：
        1- 开发、测试的时候，推荐设置为debug。信息丰富，方便定位问题，方便调试
        2- 生产环境，也就是代码正式上线运行的时候，推荐设置为info或者warning。
            不允许设置为debug，因为会产生非常多无用的日志，会导致服务器磁盘不够用
"""
import logging
from pathlib import Path

def demo01():
    logging.basicConfig(level=logging.INFO)

    logger = logging.getLogger(__file__)

    logger.debug("这是一条debug日志")
    logger.info("这是一条info日志")
    logger.warning("这是一条warning日志")
    logger.error("这是一条error日志")
    logger.critical("这是一条critical日志")

def demo02():
    """
        格式解释：
            asctime：日志的发生时间
            levelname：日志级别
            module：日志在什么文件中产生的
            lineno：日志在文件的哪一行产生的
            message：具体的日志信息
    """
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(module)s %(lineno)d - %(message)s'
    )

    logger = logging.getLogger(__file__)

    logger.debug("这是一条debug日志")
    logger.info("这是一条info日志")
    logger.warning("这是一条warning日志")
    logger.error("这是一条error日志")
    logger.critical("这是一条critical日志")

def demo03():
    log_file_path = Path(__file__).parent.parent / "logs/log_test.log"

    """
        参数解释：
            level：日志级别
            format：日志格式
            filename：日志文件路径。绝对路径、相对路径都行。推荐相对路径
            encoding：日志文件编码方式
            filemode：日志文件内容写入模式。a：追加写；w：覆盖写。推荐a
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(module)s %(lineno)d - %(message)s",
        filename=log_file_path,
        encoding="UTF-8",
        filemode="a"
    )

    logger = logging.getLogger(__file__)

    logger.debug("这是一条debug日志")
    logger.info("这是一条info日志")
    logger.warning("这是一条warning日志")
    logger.error("这是一条error日志")
    logger.critical("这是一条critical日志")

if __name__ == '__main__':
    demo03()