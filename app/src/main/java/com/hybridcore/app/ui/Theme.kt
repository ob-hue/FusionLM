package com.hybridcore.app.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

val BgDeep = Color(0xFF060A14)
val BgMid = Color(0xFF0B1222)
val BgSoft = Color(0xFF111A2E)
val Surface1 = Color(0xFF101827)
val Surface2 = Color(0xFF162033)
val Surface3 = Color(0xFF1D2A42)
val LineSoft = Color(0xFF22304A)
val TextPrimary = Color(0xFFF1F5FB)
val TextSecondary = Color(0xFFA7B3C9)
val TextMuted = Color(0xFF6C7A93)
val Cyan = Color(0xFF5EEAD4)
val CyanDeep = Color(0xFF14B8A6)
val Violet = Color(0xFFA78BFA)
val VioletDeep = Color(0xFF7C5CFA)
val Blue = Color(0xFF60A5FA)
val Amber = Color(0xFFFBBF24)
val Rose = Color(0xFFFB7185)
val Green = Color(0xFF34D399)

private val AppColors = darkColorScheme(
    primary = Cyan,
    onPrimary = Color(0xFF042F2E),
    primaryContainer = Color(0xFF134E4A),
    onPrimaryContainer = Cyan,
    secondary = Violet,
    onSecondary = Color(0xFF1E1050),
    secondaryContainer = Color(0xFF2E2358),
    onSecondaryContainer = Color(0xFFDDD6FE),
    tertiary = Amber,
    background = BgDeep,
    onBackground = TextPrimary,
    surface = Surface1,
    onSurface = TextPrimary,
    surfaceVariant = Surface2,
    onSurfaceVariant = TextSecondary,
    outline = LineSoft,
    error = Rose,
    onError = Color(0xFF3B0713),
)

private val AppType = Typography(
    displaySmall = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Bold, fontSize = 30.sp, lineHeight = 37.sp, letterSpacing = (-0.4).sp),
    headlineMedium = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Bold, fontSize = 24.sp, lineHeight = 31.sp),
    titleLarge = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Bold, fontSize = 20.sp, lineHeight = 26.sp),
    titleMedium = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.SemiBold, fontSize = 16.sp, lineHeight = 22.sp),
    titleSmall = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.SemiBold, fontSize = 14.sp, lineHeight = 20.sp),
    bodyLarge = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Normal, fontSize = 15.sp, lineHeight = 23.sp),
    bodyMedium = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Normal, fontSize = 13.sp, lineHeight = 20.sp),
    bodySmall = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Normal, fontSize = 11.5.sp, lineHeight = 17.sp),
    labelLarge = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.SemiBold, fontSize = 14.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Medium, fontSize = 12.sp, lineHeight = 16.sp),
    labelSmall = TextStyle(fontFamily = FontFamily.SansSerif, fontWeight = FontWeight.Medium, fontSize = 10.5.sp, lineHeight = 14.sp, letterSpacing = 0.4.sp),
)

@Composable
fun HybridTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = AppColors, typography = AppType, content = content)
}
