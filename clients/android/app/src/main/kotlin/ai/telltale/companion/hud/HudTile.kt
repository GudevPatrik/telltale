package ai.telltale.companion.hud

import ai.telltale.companion.model.CueReport
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val Lavender = Color(0xFFD2A8FF)
private val Blue = Color(0xFF79C0FF)
private val Green = Color(0xFF7EE787)
private val Amber = Color(0xFFF0A500)
private val Glass = Color(0xCC1A2030)

/**
 * The glanceable tile drawn on HUD glasses (and mirrored on the phone).
 * Same layout as docs/assets/anim/lens_hud.gif. Draws nothing for
 * low-confidence reports: an empty tile is the correct output then.
 */
@Composable
fun HudTile(report: CueReport?, modifier: Modifier = Modifier) {
    if (report == null || !report.displayable) return
    Column(
        modifier
            .width(240.dp)
            .clip(RoundedCornerShape(20.dp))
            .background(Glass)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).clip(CircleShape).background(Amber))
            Text("  TELLTALE", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 15.sp)
            Text("   ASTRA 6.3", color = Lavender, fontSize = 11.sp)
        }
        Bar("FACE", report.modality("face"), Lavender)
        Bar("VOICE", report.modality("voice"), Blue)
        Bar("GESTURE", report.modality("gesture"), Green)
        Row(verticalAlignment = Alignment.Bottom) {
            Text("%.2f".format(report.cueScore), color = Color.White, fontSize = 34.sp, fontWeight = FontWeight.Bold)
            Text("  cue score · ${report.confidence.name.lowercase()}", color = Amber, fontSize = 12.sp)
        }
        report.evidence.take(2).takeIf { it.isNotEmpty() }?.let {
            Text(it.joinToString(" · "), color = Color(0xFFE6EDF3), fontSize = 12.sp)
        }
    }
}

@Composable
private fun Bar(label: String, value: Double, color: Color) {
    val v by animateFloatAsState(value.toFloat().coerceIn(0f, 1f), label = label)
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = Color(0xFFC9D1D9), fontSize = 10.sp, modifier = Modifier.width(64.dp))
        Box(Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp)).background(Color(0x22FFFFFF))) {
            Box(Modifier.fillMaxWidth(v).height(6.dp).clip(RoundedCornerShape(3.dp)).background(color))
        }
    }
}
