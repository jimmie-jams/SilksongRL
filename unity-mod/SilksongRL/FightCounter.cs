using System;
using System.Globalization;
using System.Linq;
using UnityEngine;

namespace SilksongRL
{
    /// <summary>
    /// Kills and deaths under Hornet's health and right of the silk spool: the starting totals from
    /// the config (e.g. a checkpoint's) plus those since the game started.
    /// Drawn in OnGUI, after the screen capture is taken, so the agent never sees it.
    /// </summary>
    public class FightCounter : MonoBehaviour
    {
        // Positions and sizes as fractions of the screen height
        private const float Left = 0.38f;
        private const float Top = 0.135f;
        private const float FontSize = 0.026f;
        private const float LineHeight = 1.4f; // in font sizes

        private static readonly Color TextColor = new Color32(232, 226, 212, 255);
        private static readonly Color ShadowColor = new Color(0f, 0f, 0f, 0.75f);

        public static int Kills { get; private set; }
        public static int Deaths { get; private set; }

        private GUIStyle style;

        public void Initialize(int kills, int deaths)
        {
            Kills = kills;
            Deaths = deaths;
        }

        /// <summary>A stuck hero resets the fight too, but is neither a kill nor a death.</summary>
        public static void Record(TrainingEpisodeManager.EpisodeState end)
        {
            if (end == TrainingEpisodeManager.EpisodeState.BossDead)
                Kills++;
            else if (end == TrainingEpisodeManager.EpisodeState.HeroDead)
                Deaths++;
        }

        private void OnGUI()
        {
            if (!RLManager.isAgentControlEnabled || Event.current.type != EventType.Repaint)
                return;

            if (style == null)
            {
                // The game's title font, as on the boss health bar
                Font font = Resources.FindObjectsOfTypeAll<Font>()
                    .FirstOrDefault(f => f.name.IndexOf("Trajan", StringComparison.OrdinalIgnoreCase) >= 0);
                style = new GUIStyle(GUI.skin.label) { font = font, alignment = TextAnchor.UpperLeft };
            }

            float screenH = Screen.height;
            style.fontSize = Mathf.RoundToInt(screenH * FontSize);
            float line = Mathf.Round(style.fontSize * LineHeight);
            float shadow = Mathf.Max(1f, Mathf.Round(screenH * 0.0015f));
            var rect = new Rect(Mathf.Round(screenH * Left), Mathf.Round(screenH * Top), screenH * 0.4f, line);
            Label(rect, "Kills  " + Kills.ToString("N0", CultureInfo.InvariantCulture), shadow);
            rect.y += line;
            Label(rect, "Deaths  " + Deaths.ToString("N0", CultureInfo.InvariantCulture), shadow);
        }

        private void Label(Rect rect, string text, float shadow)
        {
            style.normal.textColor = ShadowColor;
            GUI.Label(new Rect(rect.x + shadow, rect.y + shadow, rect.width, rect.height), text, style);
            style.normal.textColor = TextColor;
            GUI.Label(rect, text, style);
        }
    }
}
