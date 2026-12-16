import hashlib
import io
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llama_engine as engine
from app import Chat


class Tests(unittest.TestCase):
    def test_resume(self):
        content = b'GGUF1234'
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
            engine, SHA=hashlib.sha256(content).hexdigest(), SIZE=len(content)
        ), patch.object(engine, 'urlopen') as get:
            path = Path(folder)
            (path / 'qwen.part').write_bytes(content[:4])
            response = io.BytesIO(content[4:])
            response.status = 206
            response.headers = {'Content-Range': 'bytes 4-7/8'}
            get.return_value = response
            model = engine.fetch(path, dict().update, threading.Event())
            self.assertEqual(get.call_args.args[0].get_header('Range'), 'bytes=4-')
            self.assertEqual(model.read_bytes(), content)
            self.assertEqual(model, engine.fetch(path, dict().update, threading.Event()))
            get.assert_called_once()
            model.write_bytes(b'invalid!')
            with self.assertRaises(ValueError):
                engine.fetch(path, dict().update, threading.Event())

    def test_chat(self):
        bot = engine.Engine()
        seen = {}
        def stream(**options):
            seen.update(options)
            for word in ('one', 'two'):
                yield {'choices': [{'delta': {'content': word}}]}
        bot.model = SimpleNamespace(tokenize=lambda data, **kw: data, create_chat_completion=stream)
        req = Chat(messages=[{'role':'user', 'content':'a'}, {'role':'assistant', 'content':'b'},
                             {'role':'user','content':'c'}])
        cancel = threading.Event()
        it = bot.generate(req, cancel)
        self.assertEqual(next(it), 'one')
        cancel.set()
        self.assertEqual(list(it), [])
        self.assertEqual([m['content'] for m in seen['messages']], [engine.SYSTEM, 'a', 'b', 'c'])
        req.messages[0].content = 'x' * 10000
        self.assertEqual(list(bot.generate(req, threading.Event())), ['one', 'two'])
        self.assertEqual([m['content'] for m in seen['messages']], [engine.SYSTEM, 'c'])


if __name__ == '__main__':
    unittest.main()
