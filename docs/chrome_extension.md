# Chrome extension

Speaks selected Chinese text in Cantonese from the right-click menu. It sends the text to your own speech server (`yue_server.py`), so set that up first with [arch_linux.md](arch_linux.md).

## Install

1. Open your speech server's page in Chrome and download the extension at the bottom. That copy has the server's address filled in. Unzip it and keep the folder.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Choose **Load unpacked** and pick the `speak-cantonese` folder. You can also pick the `extension` folder of this repo.
4. On the settings page that opens, check the server address and enter the token if the server uses one. Press **Save and test** and allow Chrome to reach that address.

## Update

Download the extension again, replace the files in the folder with the new ones, and press the reload arrow of **Speak Cantonese** on `chrome://extensions`. Your settings stay.

## Use

- Select Chinese text on a page, right-click, and choose **Speak "…" in Cantonese**.
- A box at the bottom of the page shows how far the speech is, then marks each word as it is spoken. It has buttons for pause, the previous and next sentence, and stop. Click a word to hear the text from there.
- Click the toolbar icon to stop too. When nothing is playing, the icon opens the settings.
- The icon shows `…` while speech is being made, `▶` while it plays, `Ⅱ` when it is paused and `!` if something went wrong. Point at the icon to read the reason.

Long selections are made sentence by sentence, so speech starts before all of it is ready. A server that can send speech while it is being made is played as the sound arrives, an older one after each sentence. The server sends sound only, so the extension works out the time of each word from the pauses and the number of syllables. The mark can be a little early or late.

Chrome does not let extensions add anything to its own pages, such as `chrome://` pages and the Chrome Web Store. There you hear the speech without the box. If you go to another page, the speech goes on and the box goes away.

The server keeps the text it speaks in its log.
