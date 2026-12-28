# The phone page: testing HomeLLaMA from other phones

Your teammates open one link on their phones. They talk to the home (or type), and the Mac does the
rest: the voice is recognised on the Mac, the model plans on the Mac, and Home Assistant switches the
devices. Their phones install nothing.

Three pieces make this work:

- **The phone page.** HomeLLaMA serves it on port 8766 next to the Mac page (port 8765, which stays
  private to the Mac). The phone page can't change settings or delete people.
- **The secret link.** Only a link with the secret opens the page. The first visit swaps the secret
  for a cookie on that phone and removes it from the address bar.
- **Tailscale Funnel.** It gives the Mac a public HTTPS address (`https://<mac>.<tailnet>.ts.net`)
  and passes visits through to port 8766. You don't need to change anything on your router.

## Part 1: one-time setup on the Mac

1. **Install Tailscale** from the Mac App Store, open it and sign in (a Google account is fine).
   Only the Mac needs it.

2. **Make the `tailscale` command work in Terminal.** With the App Store version, add this line to
   `~/.zshrc`, then open a new Terminal window:

   ```
   alias tailscale="/Applications/Tailscale.app/Contents/MacOS/Tailscale"
   ```

   With the standalone version from tailscale.com, use the app's Settings, then CLI integration,
   then Install Now instead.

   Check that it works: `tailscale status` should list your Mac.

3. **Turn on Funnel once:**

   ```
   tailscale funnel 8766
   ```

   The first time, Tailscale asks you to approve Funnel for your account in the browser. Approve it,
   then press Ctrl+C. The first time, the address can take up to 10 minutes to work for everyone.

## Part 2: each testing session

**The one-click way:** double-click **Start HomeLLaMA** on the Desktop (README.md, "Start the whole demo
with one click"). It does steps 1, 2 and 4 below, and the Mac page shows the phone link and its QR code
under **Phones**: teammates in the room scan it, and you can copy the link for the others. Ctrl+C in its
Terminal window stops everything and closes the link (step 5).

**By hand,** from `~/Projects/HomeLLaMA/training`, with the `.venv` active:

1. **Start HomeLLaMA with the phone page:**

   ```
   python -m homellama --ui --remote --execute --home esp
   ```

   Wait for `Ready.` (Leave out `--execute` for a dry run, and `--home esp` to use the demo devices
   instead of the ESP board.)

2. **Open the link to the internet** (in a second Terminal window):

   ```
   tailscale funnel --bg --https=443 8766
   ```

3. **Get the link to send** (or take it from the Mac page, under Phones, with its QR code):

   ```
   python -m homellama.remote link
   ```

   Send that link only to your teammates, privately. Don't post it in a group or paste it into a
   chat with anyone else, this one included: the link is the password.

4. **Keep the Mac awake** while people test: keep it plugged in, keep the lid open, and run this in
   another Terminal window (Ctrl+C stops it):

   ```
   caffeinate -dis
   ```

5. **When you're done**, close the link:

   ```
   tailscale funnel --bg --https=443 8766 off
   ```

   `tailscale funnel status` shows whether it is open.

To try the page on the Mac itself without Funnel, use `python -m homellama.remote link --local`.

## What your teammates do

- **First visit:** they type a name and read three short sentences. That saves their voice on the
  Mac. "I've already set up my voice" skips this.
- **Talking:** tap the microphone and speak. Recording stops by itself when they pause, or they can
  tap again to send. They can also type.
- **Replies are read out loud.** The speaker button at the top turns that off.
- **Who is speaking comes from the voice, every time.** Nothing about the person is kept on the
  phone, so if someone else picks up the same phone, the home recognises them by their voice.
  - **Typed commands** use whoever last spoke on that page, for 5 minutes. After that they run as the
    guest.
  - **New person** at the top sets up a second person on the same phone.
- **Changing a preference:** they just say it, like "my favourite playlist is Lo-fi Beats" or
  "change my usual AC temperature to 24". It saves to whoever's voice said it.
- **Unlocking doors and opening the garage** are approved by voice, once: the plan itself asks them to
  say "yes, I confirm that", and that answer runs it if it's the voice of the person who asked. Typing
  yes or tapping a button doesn't count.
  Typing yes doesn't count.
- **The board** at the top shows the five ESP LEDs as Home Assistant reports them, so testers can see
  the hardware respond.

## If someone set up their voice on the Mac and the phone doesn't recognise them

A phone's microphone sounds different from the Mac's, so it helps to add a few samples recorded on the
phone. The phone page won't let anyone add samples to an existing name on their own, because otherwise
anyone with the link could take over that person's voice. To allow it:

1. On the Mac page, open the person under **Household** and press **Add voice from a phone**.
2. Within 10 minutes, on the phone or iPad, tap **New person**, type the same name and read the three
   sentences.

The new samples are added to the ones already saved; preferences and learned plans stay as they are.
It works once, so press the button again for a second phone. From Terminal, the same thing is
`python -m homellama.remote allow-voice NAME`.

## A new link

Press **New link** under Phones on the Mac page, or run:

```
python -m homellama.remote new-link
```

The old link stops working, and phones that used it need the new one. Do this if the link was shared
with someone it shouldn't have been.

## If something doesn't work

| What they see | What to do |
|---|---|
| "This page needs its link" | They opened the address without the secret, or their browser cleared its cookies. Send the link again. |
| "Can't reach the home" | The Mac is asleep, HomeLLaMA isn't running, or Funnel is off (`tailscale funnel status`). |
| "The microphone is blocked" | They need to allow the microphone for the site in their browser's settings. On iPhone, open the link in Safari. |
| Their voice comes out as the guest | They haven't set up their voice through the phone yet: New person, then their name. If the name is taken, see the section above. |
| "The board isn't connected right now" | The ESP is off or offline, or the broker isn't running (ESP_DEMO.md). |
