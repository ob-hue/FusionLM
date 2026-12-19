package com.hybridcore.app.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun Backdrop() {
    Box(
        Modifier
            .fillMaxSize()
            .background(Brush.verticalGradient(listOf(BgDeep, BgMid, Color(0xFF080D1A))))
    ) {
        Canvas(Modifier.fillMaxSize()) {
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(Violet.copy(alpha = 0.17f), Color.Transparent),
                    center = Offset(size.width * 0.93f, size.height * 0.06f),
                    radius = size.width * 0.95f
                ),
                radius = size.width * 0.95f,
                center = Offset(size.width * 0.93f, size.height * 0.06f)
            )
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(Cyan.copy(alpha = 0.10f), Color.Transparent),
                    center = Offset(size.width * 0.00f, size.height * 0.46f),
                    radius = size.width * 0.85f
                ),
                radius = size.width * 0.85f,
                center = Offset(size.width * 0.00f, size.height * 0.46f)
            )
        }
    }
}

@Composable
fun GlassCard(
    modifier: Modifier = Modifier,
    shape: RoundedCornerShape = RoundedCornerShape(24.dp),
    color: Color = Surface1.copy(alpha = 0.9f),
    borderColor: Color = LineSoft.copy(alpha = 0.75f),
    contentPadding: PaddingValues = PaddingValues(18.dp),
    content: @Composable BoxScope.() -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = shape,
        color = color,
        border = BorderStroke(1.dp, borderColor),
        content = {
            Box(Modifier.padding(contentPadding), content = content)
        }
    )
}

@Composable
fun Pill(
    text: String,
    color: Color,
    modifier: Modifier = Modifier,
    bg: Color = color.copy(alpha = 0.12f),
    border: Boolean = true,
    fontSize: Int = 10,
) {
    Box(
        modifier
            .clip(RoundedCornerShape(50))
            .background(bg)
            .then(if (border) Modifier.border(1.dp, color.copy(alpha = 0.28f), RoundedCornerShape(50)) else Modifier)
            .padding(horizontal = 9.dp, vertical = 4.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(text, color = color, fontSize = fontSize.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
    }
}

@Composable
fun GradientButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    icon: ImageVector? = null,
    colors: List<Color> = listOf(Cyan, Color(0xFF7DD3FC)),
    contentColor: Color = Color(0xFF04212B),
    height: Dp = 52.dp,
) {
    val shape = RoundedCornerShape(17.dp)
    Box(
        modifier
            .height(height)
            .clip(shape)
            .background(
                if (enabled) Brush.horizontalGradient(colors)
                else Brush.horizontalGradient(listOf(Surface3, Surface3))
            )
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 18.dp)) {
            if (icon != null) {
                Icon(icon, contentDescription = null, tint = if (enabled) contentColor else TextMuted, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
            }
            Text(
                text,
                color = if (enabled) contentColor else TextMuted,
                style = MaterialTheme.typography.labelLarge,
                fontWeight = FontWeight.Bold,
                maxLines = 1
            )
        }
    }
}

@Composable
fun GhostButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    icon: ImageVector? = null,
    height: Dp = 52.dp,
    contentColor: Color = TextPrimary,
) {
    val shape = RoundedCornerShape(17.dp)
    Box(
        modifier
            .height(height)
            .clip(shape)
            .background(Surface2.copy(alpha = 0.6f))
            .border(1.dp, LineSoft, shape)
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 15.dp)) {
            if (icon != null) {
                Icon(icon, contentDescription = null, tint = if (enabled) contentColor else TextMuted, modifier = Modifier.size(17.dp))
                Spacer(Modifier.width(6.dp))
            }
            Text(text, color = if (enabled) contentColor else TextMuted, style = MaterialTheme.typography.labelLarge, maxLines = 1)
        }
    }
}

@Composable
fun BrandMark(size: Dp = 40.dp) {
    Box(
        Modifier
            .size(size)
            .clip(RoundedCornerShape((size.value * 0.3f).dp))
            .background(Brush.linearGradient(listOf(Violet, Cyan)))
            .border(1.dp, Color.White.copy(alpha = 0.25f), RoundedCornerShape((size.value * 0.3f).dp)),
        contentAlignment = Alignment.Center
    ) {
        Text(
            "F",
            color = Color(0xFF071321),
            fontWeight = FontWeight.Black,
            fontSize = (size.value * 0.48f).sp
        )
    }
}

@Composable
fun SectionLabel(text: String, color: Color = Cyan) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(6.dp).clip(CircleShape).background(color))
        Spacer(Modifier.width(7.dp))
        Text(text, color = color, style = MaterialTheme.typography.labelSmall, letterSpacing = 1.4.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
fun ThinDivider(color: Color = LineSoft.copy(alpha = 0.6f)) {
    Box(Modifier.fillMaxWidth().height(1.dp).background(color))
}

@Composable
fun EmptyStateText(text: String, modifier: Modifier = Modifier) {
    Text(text, color = TextMuted, style = MaterialTheme.typography.bodySmall, modifier = modifier)
}
