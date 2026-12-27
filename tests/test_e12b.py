import json
import subprocess
import unittest
from unittest.mock import patch

from src.deployment import setup_telegram as setup


class SetupTests(unittest.TestCase):
    def test_rejects_forwarded_or_ambiguous_destination(self):
        message = {"text": "/start@bot sample", "chat": {"id": 1, "type": "private"}}
        other = dict(message, chat={"id": -2, "type": "supergroup"})
        for updates in ([], [{"message": dict(message, forward_origin={1: "test"})}],
                        [{"message": message}, {"message": other}]):
            with self.assertRaises(ValueError):
                setup.find_chat(updates, message["text"])
        self.assertEqual(setup.find_chat([{"message": other}], message["text"])["id"], -2)

    @patch("src.deployment.setup_telegram.build")
    @patch("src.deployment.setup_telegram.shutil.which", return_value="wrangler")
    @patch("src.deployment.setup_telegram.sys.stdin.isatty", return_value=True)
    @patch("src.deployment.setup_telegram.sys.stdout.isatty", return_value=True)
    @patch("src.deployment.setup_telegram.secrets.token_hex", return_value="nonce")
    @patch("src.deployment.setup_telegram.telegram")
    @patch("src.deployment.setup_telegram.getpass.getpass")
    @patch("builtins.input", side_effect=["", "OK"])
    @patch("builtins.print")
    @patch("src.deployment.setup_telegram.subprocess.run")
    def test_token_only_in_pipe(self, run, output, user_input, token, api, *mocks):
        token.return_value = "123456:" + "z" * 32
        api.side_effect = [{"username": "bot"}, {}, [{"message": {
            "text": "/start@bot nonce", "chat": {"type": "group", "id": -1234, "title": "Demo"}}}]]
        run.return_value = subprocess.CompletedProcess([], 0)
        setup.configure()
        self.assertEqual(run.call_count, 2)
        self.assertNotIn(token.return_value, str(output.call_args_list))
        self.assertNotIn(token.return_value, str([c.args for c in run.call_args_list]))
        payload = json.loads(run.call_args_list[0].kwargs["input"])
        self.assertEqual(payload["TELEGRAM_CHAT_ID"], "-1234")
        self.assertRegex(payload["OPERATOR_KEY"], r"^cr_[\w-]{43}$")
