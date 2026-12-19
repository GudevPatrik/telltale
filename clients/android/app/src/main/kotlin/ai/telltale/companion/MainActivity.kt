package ai.telltale.companion

import ai.telltale.companion.capture.PhoneCameraSource
import ai.telltale.companion.consent.ConsentGate
import ai.telltale.companion.hud.HudTile
import ai.telltale.companion.model.CueReport
import ai.telltale.companion.model.SessionRequest
import ai.telltale.companion.net.ConsentRefused
import ai.telltale.companion.net.TelltaleSocket
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.lifecycle.lifecycleScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    private val socket = TelltaleSocket(BuildConfig.TELLTALE_SERVER)
    private val bridge by lazy { Bridge(lifecycleScope) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { Screen() }
    }

    @Composable
    private fun Screen() {
        var alias by remember { mutableStateOf("") }
        var confirmed by remember { mutableStateOf(false) }
        var status by remember { mutableStateOf("Not connected") }
        var last by remember { mutableStateOf<CueReport?>(null) }
        val scope = rememberCoroutineScope()

        LaunchedEffect(Unit) { socket.reports.collect { last = it } }

        Column(Modifier.padding(24.dp)) {
            OutlinedTextField(alias, { alias = it }, label = { Text("Alias of the other person") })
            Row { Checkbox(confirmed, { confirmed = it }); Text("They agreed to be recorded and analysed") }
            Button(onClick = {
                val source = PhoneCameraSource(this@MainActivity, this@MainActivity)
                when (val d = ConsentGate.check(alias, "research", confirmed, source.recordingIndicatorOn)) {
                    is ConsentGate.Decision.Refused -> status = d.reason
                    ConsentGate.Decision.Allowed -> scope.launch {
                        status = try {
                            withContext(Dispatchers.IO) { socket.openSession(SessionRequest(source.key, alias)) }
                            bridge.start(socket, source)
                            "Calibrating: ask neutral questions for about a minute"
                        } catch (e: ConsentRefused) {
                            e.message ?: "Refused"
                        }
                    }
                }
            }) { Text("Start") }
            Button(onClick = { scope.launch(Dispatchers.IO) { socket.baselineDone() }; status = "Live" }) { Text("Baseline done") }
            Button(onClick = { bridge.stop(withdraw = true); status = "Stopped, data discarded" }) { Text("Stop and withdraw") }
            Text(status, Modifier.padding(vertical = 12.dp))
            HudTile(last)
        }
    }
}
