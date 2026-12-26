# Chrome extension

Speaks selected Chinese text in Cantonese from the right-click menu. It sends the text to your own speech server (`yue_server.py`), so set that up first with [arch_linux.md](arch_linux.md).

## Install

1. Open your speech server's page in Chrome and download the extension at the bottom. That copy has the server's address filled in. Unzip it and keep the folder.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Choose **Load unpacked** and pick the `speak-cantonese` folder. You can also pick the `extension` folder of this repo.
4. On the settings page that opens, check the server address and enter the token if the server uses one. Press **Save and test** and allow Chrome to reach that address.

## Use

- Select Chinese text on a page, right-click, and choose **Speak "…" in Cantonese**.
- Click the toolbar icon to stop. When nothing is playing, the icon opens the settings.
- The icon shows `…` while speech is being made, `▶` while it plays and `!` if something went wrong. Point at the icon to read the reason.

Long selections are spoken a few sentences at a time, so speech starts before all of it is ready. The server keeps the text it speaks in its log.
