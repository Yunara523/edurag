import asyncio
import json
import os
import re
import secrets
import time
import uuid
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Form, Depends, Query, UploadFile, File, Header
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect, WebSocket

from base.config import config
from base.logger import logger
from main import IntegratedQASystem
from rag_qa.core.kb_manager import KBManager

app = FastAPI(title="黑马程序员RAG检索系统", description="描述：黑马程序员RAG检索系统")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

qa_system = IntegratedQASystem()
kb_manager = KBManager(vector_store=qa_system.rag.vector_store)

GREETING_PATTERNS = [
    {
        "pattern": r"^(你好|您好|hi|hello)",
        "response": "你好！我是黑马程序员，专注于为学生答疑解惑，很高兴为你服务！"
    },
    {
        "pattern": r"^(你是谁|您是谁|你叫什么|你的名字|who are you)",
        "response": "我是黑马程序员，你的智能学习助手，致力于提供 IT 教育相关的解答！"
    },
    {
        "pattern": r"^(在吗|在不在|有人吗)",
        "response": "我在！我是黑马程序员，随时为你解答问题！"
    },
    {
        "pattern": r"^(干嘛呢|你在干嘛|做什么)",
        "response": "我正在待命，随时为你解答 IT 学习相关的问题！有什么我可以帮你的？"
    },
    {
        "pattern":  r'^(吃了吗|你吃饭了吗|你吃了吗|你吃了什么|你吃啥了|你吃了啥)',
        "response": "我不需要吃饭，随时为你解答 IT 学习相关的问题！有什么我可以帮你的？"
    }
]

class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    is_streaming: bool
    session_id: str
    processing_time: float

@app.get(path="/")
async def index():
    return FileResponse("static/index.html")

@app.post("/api/create_session")
async def create_session():
    session_id = str(uuid.uuid4())
    return {"session_id":session_id}

@app.get("/api/history/{session_id}")
async def get_history(session_id:str):
    history_list = qa_system.get_session_history(session_id)
    return {"session_id":session_id,"history":history_list}


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    success = qa_system.clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    raise HTTPException(status_code=500, detail="清除历史记录失败")


def check_greeting(query: str) -> Optional[str]:
    query_text = query.strip()
    for pattern_info in GREETING_PATTERNS:
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            return pattern_info["response"]
    return None


@app.post("/api/query")
async def query(request: QueryRequest):
    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    greeting_response = check_greeting(request.query)
    if greeting_response:
        return {
            "answer": greeting_response,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }

    answer, need_rag = qa_system.faq.query(request.query, threshold=config.BM25_THRESHOLD)

    if need_rag:
        return {
            "answer": "请使用WebSocket接口获取流式响应",
            "is_streaming": True,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }

    return {
        "answer": answer,
        "is_streaming": False,
        "session_id": session_id,
        "processing_time": time.time() - start_time
    }


@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            request_data = json.loads(data)

            query = request_data.get("query")
            source_filter = request_data.get("source_filter")
            session_id = request_data.get("session_id", str(uuid.uuid4()))
            start_time = time.time()

            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.send_json({
                    "type": "start",
                    "session_id": session_id
                })

            greeting_response = check_greeting(query)
            if greeting_response:
                if websocket.client_state == websocket.client_state.CONNECTED:
                    await websocket.send_json({
                        "type": "token",
                        "token": greeting_response,
                        "session_id": session_id
                    })
                    await websocket.send_json({
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time
                    })
                continue

            gen_queue = asyncio.Queue()

            def _run_query():
                try:
                    for item in qa_system.query(query, source=source_filter, session_id=session_id):
                        gen_queue.put_nowait(item)
                finally:
                    gen_queue.put_nowait(None)

            task = asyncio.get_event_loop().run_in_executor(None, _run_query)

            collected_answer = ""
            while True:
                item = await gen_queue.get()
                if item is None:
                    break
                token, is_complete = item
                collected_answer += token

                if is_complete:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break

                if token and websocket.client_state == websocket.client_state.CONNECTED:
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })

                await asyncio.sleep(0.01)

            await task

    except WebSocketDisconnect as e:
        logger.error(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
        if websocket.client_state == websocket.client_state.CONNECTED:
            await websocket.send_json({
                "type": "error",
                "error": str(e)
            })
    finally:
        try:
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.close()
        except Exception as e:
            logger.error(f"Error closing WebSocket: {str(e)}")


KB_TOKENS: Dict[str, Dict[str, Any]] = {}


async def require_admin(authorization: Optional[str] = Header(None)) -> str:
    """
    从请求头 Authorization: Bearer <令牌> 中取出令牌并校验
    :param authorization: 请求头原文，形如 "Bearer 3f2a9c..."
    :return: 已登录的管理员账号（接口里用它记审计日志，知道是谁改的知识库）
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="未登录，请先登录")
    token = authorization[len("Bearer "):].strip()

    record = KB_TOKENS.get(token)
    if not record:
        raise HTTPException(status_code=401, detail="登录已失效，请重新登录")

    if record["expires_at"] < time.time():
        KB_TOKENS.pop(token, None)
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录")

    return record["username"]


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/kb/login")
async def kb_login(request: LoginRequest):
    """
    管理员账号密码登录

    账号密码来自 config.ini 的 [app] 段（该文件已被 gitignore，不会提交到代码仓库），
    默认账号 heima / 密码 123456，可用环境变量 KB_ADMIN_USERNAME / KB_ADMIN_PASSWORD 覆盖。
    注意：这是唯一不需要令牌的 /api/kb 接口，否则"登录也要先登录"就死循环了。
    """
    username_ok = secrets.compare_digest(request.username or "", config.KB_ADMIN_USERNAME)
    password_ok = secrets.compare_digest(request.password or "", config.KB_ADMIN_PASSWORD)
    if not (username_ok and password_ok):
        logger.warning(f"知识库管理员登录失败，账号：{request.username}")
        raise HTTPException(status_code=401, detail="账号或密码错误")

    token = secrets.token_hex(32)
    KB_TOKENS[token] = {
        "username": request.username,
        "expires_at": time.time() + config.KB_TOKEN_EXPIRE_MINUTES * 60,
    }
    logger.info(f"知识库管理员登录成功：{request.username}")
    return {
        "token": token,
        "username": request.username,
        "expires_in_minutes": config.KB_TOKEN_EXPIRE_MINUTES,
    }


@app.post("/api/kb/logout")
async def kb_logout(admin_user: str = Depends(require_admin), authorization: Optional[str] = Header(None)):
    """退出登录：把令牌从内存中删掉，该令牌立刻失效（即使被别人拿到也用不了）"""
    KB_TOKENS.pop(authorization[len("Bearer "):].strip(), None)
    logger.info(f"知识库管理员退出登录：{admin_user}")
    return {"status": "success"}


@app.get("/api/kb/files")
async def list_kb_files(admin_user: str = Depends(require_admin)):
    """
    返回知识库文件列表 + 孤儿数据列表
    列表以磁盘目录为"真相源"，再和 Milvus 双向比对，从而发现两类不一致：
      1.有文件、没索引（status=unindexed）-> 前端给"重建"按钮；
      2.有索引、没文件（orphans）        -> 前端给"清理"按钮。
    每个文件都要查一次 Milvus 统计块数，属于阻塞 IO，所以放到线程池执行，避免阻塞事件循环。
    """
    try:
        return await asyncio.get_event_loop().run_in_executor(None, kb_manager.list_files)
    except Exception as e:
        logger.error(f"获取知识库列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取知识库列表失败: {str(e)}")


@app.post("/api/kb/upload")
async def upload_kb_file(
        file: UploadFile = File(...),
        source: str = Form(...),
        overwrite: bool = Form(False),
        admin_user: str = Depends(require_admin)
):
    """
    上传一个文档到指定学科的知识库

    接口只做 校验 + 落盘 + 入队 就立即返回，解析与向量化由后台线程串行执行。
    原因：OCR + bge-m3 向量化是分钟级操作，同步执行必然导致 HTTP 请求超时。
    前端拿到返回后轮询 /api/kb/files 看状态：pending -> indexing -> ready / failed

    同名文件的处理：overwrite=True 时走"先删旧向量、再写新向量"的覆盖流程，
                  等价于"删除旧文件 + 上传新文件"，不保留历史版本。
    """
    logger.info(f"管理员 {admin_user} 上传知识库文件：{source}/{file.filename}，同名覆盖：{overwrite}")

    content = await file.read()
    try:
        return await asyncio.get_event_loop().run_in_executor(
            None, kb_manager.save_upload, source, file.filename, content, overwrite
        )
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"上传知识库文件失败: {e}")
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")


@app.delete("/api/kb/files")
async def delete_kb_file(
        source: str = Query(...),
        file_name: str = Query(...),
        admin_user: str = Depends(require_admin)
):
    """
    删除一个知识库文件：先删 Milvus 向量，再删磁盘文件
    顺序不能反：先删向量用户立刻检索不到（业务马上生效）；
              磁盘文件后删，失败还能重试，不会留下"文件没了但向量还在"的孤儿数据。
    """
    logger.info(f"管理员 {admin_user} 删除知识库文件：{source}/{file_name}")
    try:
        return await asyncio.get_event_loop().run_in_executor(
            None, kb_manager.delete_file, source, file_name
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"删除知识库文件失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除失败: {str(e)}")


@app.post("/api/kb/rebuild")
async def rebuild_kb_file(
        source: str = Form(...),
        file_name: str = Form(...),
        admin_user: str = Depends(require_admin)
):
    """
    重新为某个已存在的文件建立索引
    场景：磁盘上有文件但向量块数为 0（上次索引失败、或进程中途崩溃），点"重建"即可修复
    """
    try:
        return await asyncio.get_event_loop().run_in_executor(
            None, kb_manager.rebuild_file, source, file_name
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"重建索引失败: {e}")
        raise HTTPException(status_code=500, detail=f"重建失败: {str(e)}")


@app.post("/api/kb/clean_orphan")
async def clean_kb_orphan(
        source: str = Form(...),
        file_name: str = Form(...),
        admin_user: str = Depends(require_admin)
):
    """
    只删向量、不动磁盘文件（磁盘上本来就没有这个文件）
    场景：文件被手工从目录里删掉了，但向量还在库里，用户仍能检索到已删除的内容
    """
    try:
        return await asyncio.get_event_loop().run_in_executor(
            None, kb_manager.clean_orphan, source, file_name
        )
    except Exception as e:
        logger.error(f"清理孤儿数据失败: {e}")
        raise HTTPException(status_code=500, detail=f"清理失败: {str(e)}")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/api/sources")
async def get_sources():
    return {"sources": qa_system.config.VALID_SOURCES}


if __name__ == '__main__':
    """
        测试数据
            走FAQ 如何创建线程安全的单例对象
            走RAG
                专业问题    黑马程序员ai课程7.5版本大纲是什么样的
    """
    import uvicorn

    """
        查看端口号的占用情况
            Linux命令  netstat -nlp | grep 8090
            windows命令  netstat -ano | findstr 8090
    """
    uvicorn.run(app="app:app",host="0.0.0.0",port=8090)










